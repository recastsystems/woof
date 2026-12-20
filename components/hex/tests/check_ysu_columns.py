"""YSU pressure-coordinate budget on all columns of a real initialization.

Use initialized thermodynamic profiles and winds, prescribed surface
fluxes and a hydrostatic pressure thickness from the dry layer masses.
Only the isolated MMM solve is exercised. No time integration of the
land state or conversion of the results into dycore tendencies occurs.
"""

import argparse
import ctypes as ct
import itertools
import json
import multiprocessing
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
from mpas_ysu_v842.oracle import constants, ysu


def kernel(folder):
    source = (
        """
#define YSU_HOST_WITNESS
#define __global__
struct Dim { int x; };
static Dim blockDim{1}, blockIdx{0}, threadIdx{0};
"""
        + ysu._CUDA_BODY
        + ysu._CUDA_LAUNCH
        + """
extern "C" void run(const unsigned long long *a, const float *s, const int *f,
                    float *w, int *error, int ncol) {
    for (threadIdx.x=0; threadIdx.x < ncol; ++threadIdx.x)
        ysu_v842_columns(a,s,f,w,error,ncol,0,ncol);
}
"""
    )
    so = Path(folder) / "host.so"
    subprocess.run(
        [
            "c++",
            "-x",
            "c++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "-",
            "-o",
            str(so),
        ],
        input=source.encode(),
        check=True,
    )
    call = ct.CDLL(str(so)).run
    call.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
    call.restype = None
    return call


def fit_wind(d, lo, hi, velocity, angle):
    # Fit the cell vector to the available edge-normal observations.
    # This prescribes a wind profile without invoking dycore diagnostics.
    edges_on_cell = d["edgesOnCell"][lo:hi].astype("i") - 1
    valid = (np.arange(edges_on_cell.shape[1]) < d["nEdgesOnCell"][lo:hi][:, None]) & (
        edges_on_cell >= 0
    )
    bearing = angle[edges_on_cell]
    # At a pole the local true north at each incident edge has a
    # different orientation. Parallel transport along each meridian
    # rotates its bearing into the cell's chosen longitude frame.
    lat = d["latCell"][lo:hi].astype("d")
    for j in np.flatnonzero(abs(abs(lat) - np.pi / 2) <= np.finfo("f").eps):
        e = edges_on_cell[j, valid[j]]
        edge_lon = np.array([d["lonEdge"][k] for k in e], "d")
        bearing[j, valid[j]] += np.sign(lat[j]) * (edge_lon - d["lonCell"][lo + j])
    x = np.cos(bearing) * valid
    y = np.sin(bearing) * valid
    xx, yy, xy = ((a * b).sum(axis=1) for a, b in ((x, x), (y, y), (x, y)))
    determinant = xx * yy - xy * xy
    assert np.all(determinant > np.finfo("f").eps * (xx + yy) ** 2)
    obs = velocity[edges_on_cell]
    xu, yu = (np.einsum("cjk,cj->kc", obs, a) for a in (x, y))
    ux = np.ascontiguousarray((xu * yy - yu * xy) / determinant, "f")
    vx = np.ascontiguousarray((yu * xx - xu * xy) / determinant, "f")
    return ux, vx


def test_polar_wind_fit():
    # The five normal observations point south / north at five longitudes.
    # Express them in a single tangent basis at each pole.
    sign = np.array([1.0, -1.0])
    lon = np.arange(5) * (2.0 * np.pi / 5.0)
    ref = np.array([1.2, 0.35])
    geom = {
        "latCell": sign * np.pi / 2,
        "lonCell": ref,
        "lonEdge": np.tile(lon, 2),
        "edgesOnCell": np.arange(1, 11).reshape(2, 5),
        "nEdgesOnCell": np.array([5, 5]),
    }
    angle = np.repeat(-sign * np.pi / 2, 5).astype("f").astype("d")
    az = sign[:, None] * (lon - ref[:, None] - np.pi / 2)
    obs = 12 * np.cos(az) - 7 * np.sin(az)
    u, v = fit_wind(geom, 0, 2, obs.reshape(-1, 1), angle)
    np.testing.assert_allclose(u, 12, atol=2e-6)
    np.testing.assert_allclose(v, -7, atol=2e-6)


def residual_terms(change, flux, scale):
    residual = change - flux
    exceedance = abs(residual) > scale
    flagged = np.where(exceedance, residual, 0.0)
    return np.stack(
        [change, flux, residual, abs(residual), scale, exceedance, flagged, abs(flagged)]
    )


def test_step_crossings_before_cancellation():
    # Three calls. The last is below the local screen and must be excluded.
    zero = np.zeros(2)
    ones = np.ones(2)
    fields = sum(
        residual_terms(np.array(deltas), zero, ones)
        for deltas in ([2, -3], [-2, 2], [0.25, 0.75])
    )
    np.testing.assert_array_equal(fields[5], [2, 2])
    np.testing.assert_array_equal(fields[6], [0, -1])
    np.testing.assert_array_equal(fields[7], [4, 5])


def column(d, lo, hi, dt, call, omit, velocity, angle, hours=0):
    def profile(key):
        return np.ascontiguousarray(d[key][0, lo:hi].T, "f")

    def flat(key):
        return np.ascontiguousarray(d[key][:].reshape(-1)[lo:hi], "f")

    values = constants()
    values["dt"] = dt
    cp, rd, g, ep = (float(values[k]) for k in ("cp", "rd", "g", "ep1"))
    theta = profile("theta")
    nz, n = theta.shape
    dz = np.diff(d["zgrid"][lo:hi].astype("d"), axis=1).T
    rho = profile("rho")
    m = rho * dz
    edges = np.empty((nz + 1, n), "f")
    # Infer a lid using the uppermost mass-point EOS pressure.
    q = profile("qv")
    top = (rd * rho[-1].astype("d") * theta[-1] * (1 + ep * q[-1]) / 1.0e5) ** (
        cp / (cp - rd)
    ) * 1.0e5
    edges[-1] = np.maximum(top - 0.5 * g * m[-1], 1.0)
    edges[:-1] = edges[-1] + g * np.cumsum(m[::-1], axis=0)[::-1]
    mass = (edges[:-1].astype("d") - edges[1:]) / g
    assert mass.min() > 0.0
    mid = (edges[:-1] + edges[1:]) * 0.5
    pi = (mid / 1.0e5) ** np.float32(rd / cp)
    ux, vx = fit_wind(d, lo, hi, velocity, angle)
    a = {
        "dz8w2d": dz,
        "pi2d": pi,
        "tx": theta * pi,
        "p2d": mid,
        "p2di": edges,
        "qvx": q,
        "qcx": profile("qc"),
        "qix": profile("qi"),
        "ux": ux,
        "vx": vx,
        "psfcpa": edges[0],
        "xland": flat("xland"),
        "u10": flat("u10"),
        "v10": flat("v10"),
        "rthraten": np.zeros_like(theta),
        "wspd": np.maximum(np.hypot(ux[0], vx[0]), 1),
    }
    for key, value in {
        "ust": 0.5,
        "znt": 0.1,
        "psim": 5,
        "psih": 5,
        "hfx": 240,
        "qfx": 0.00015,
        "br": -0.03,
        "ctopo": 1,
        "ctopo2": 1,
        "uox": 0,
        "vox": 0,
    }.items():
        a[key] = np.full(n, value, "f")
    for key in ysu._OUTPUT_LEVEL:
        a[key] = np.zeros_like(theta)
    for key in ysu._OUTPUT_SURFACE + ("dtsfc", "dqsfc", "dusfc", "dvsfc"):
        a[key] = np.zeros(n, "i" if key == "kpbl1d" else "f")
    for key, array in a.items():
        if key != "kpbl1d":
            a[key] = np.ascontiguousarray(array, "f")
        shape = (
            (nz + 1, n)
            if key == "p2di"
            else ((nz, n) if key in ysu._OUTPUT_LEVEL + ysu._REQUIRED_LEVEL else (n,))
        )
        assert a[key].shape == shape, (key, a[key].shape, shape)
    ptrs = np.array(
        [a[k].ctypes.data if k in a else 0 for k in ysu.ARRAY_ARGUMENTS], "u8"
    )
    floats = np.array([values[k] for k in ysu.FLOAT_ARGUMENTS], "f")
    flags = np.array([1, 1, nz, nz + 1, 0, 0, 1, 1, 0], "i")
    work = np.empty(ysu.WORKSPACE_ARRAYS * (nz + 2) * n, "f")
    status = np.zeros(n, "i")
    out = {}
    steps = int(3600 / dt) if hours else 1
    for iteration in range(steps * max(hours, 1)):
        hour = iteration // steps + 1 if hours else None
        q, ux, vx = a["qvx"], a["ux"], a["vx"]
        call(*(x.ctypes.data for x in (ptrs, floats, flags, work, status)), n)
        assert not status.any()

        updated = {}
        if hours:
            updated = {
                k: a[src] + a[rate] * np.float32(dt)
                for k, src, rate in [
                    ("u", "ux", "utnp"),
                    ("v", "vx", "vtnp"),
                    ("qv", "qvx", "qvtnp"),
                    ("qc", "qcx", "qctnp"),
                    ("qi", "qix", "qitnp"),
                    ("temperature", "tx", "ttnp"),
                ]
            }
            updated["cp_T_proxy"] = cp * updated["temperature"].astype("d")
            updated["cp_theta"] = updated["cp_T_proxy"] / pi
            for k in ("u", "v", "qv", "qc", "qi"):
                updated[k] = updated[k].astype("d")

        def add(field, unit, old, rate, source, updated=updated, hour=hour):
            stock = mass * old
            if hours:
                # Compare actual rounded storage with the independent flux.
                delta = mass * (updated[field] - old)
            else:
                delta = mass * rate * dt
            flux = np.broadcast_to(0 if omit else source * dt, (n,))
            change = delta.sum(axis=0)
            scale = 2**-23 * ((abs(stock) + abs(stock + delta)).sum(axis=0) + abs(flux))
            item = (unit, residual_terms(change, flux, scale))

            key = (hour, field)
            if key not in out:
                out[key] = item
            else:
                out[key][1][:] += item[1]

        add("qv", "kg/m2", q, a["qvtnp"], a["qfx"].astype("d"))
        add("qc", "kg/m2", a["qcx"], a["qctnp"], 0)
        add("qi", "kg/m2", a["qix"], a["qitnp"], 0)
        # The solve uses potential temperature and divides its heat source
        # by cp. Dry sensible energy at fixed Exner is reported separately.
        add(
            "cp_theta",
            "J/m2",
            cp * a["tx"].astype("d") / pi,
            cp * a["ttnp"].astype("d") / pi,
            a["hfx"].astype("d"),
        )
        add(
            "cp_T_proxy",
            "J/m2",
            cp * a["tx"].astype("d"),
            cp * a["ttnp"].astype("d"),
            a["hfx"].astype("d"),
        )
        # The lower diagonal contains implicit drag over 2*dt. Recover
        # the end velocity from the exported rate, then evaluate stress.
        speed = np.hypot(ux[0].astype("d"), vx[0]) + 1.0e-9
        surface_density = edges[0] / (
            rd * a["tx"][0].astype("d") * (1 + ep * q[0].astype("d"))
        )
        drag = (
            surface_density
            * a["ust"].astype("d") ** 2
            * speed
            / a["wspd"].astype("d") ** 2
        )
        for label, wind, tend in (("u", ux, a["utnp"]), ("v", vx, a["vtnp"])):
            stress = -drag * (wind[0].astype("d") + 2 * dt * tend[0].astype("d"))
            add(label, "kg/(m s)", wind, tend, stress)

        if hours:
            for field, src in (
                ("u", "ux"),
                ("v", "vx"),
                ("qv", "qvx"),
                ("qc", "qcx"),
                ("qi", "qix"),
                ("temperature", "tx"),
            ):
                a[src][...] = updated[field]
            for name in ("dtsfc", "dqsfc", "dusfc", "dvsfc"):
                a[name].fill(0.0)
    return out


def batch(task):
    path, start, stop, dt, omit, hours = task
    totals = {}
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        for lo in range(start, stop, 1024):
            hi = min(lo + 1024, stop)
            for key, (unit, item) in column(
                d, lo, hi, dt, host_call, omit, wind, angles, hours
            ).items():
                z = totals.setdefault(key, (unit, np.zeros(8)))[1]
                z[:5] += item[:5] @ weights[lo:hi]
                z[5] += item[5].sum()
                z[6:] += item[6:] @ weights[lo:hi]
    return totals


def check(path, dt, call, omit, hours, jobs):
    # Fork after closing the NetCDF handle. Read-only geometry and
    # the test library are shared, each process reopens its own input.
    global host_call, wind, angles, weights
    host_call = call
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        area = d["areaCell"][:].reshape(-1).astype("d")
        weights = area / area.sum()
        wind = d["u"][0]
        angles = d["angleEdge"][:].astype("d")
        levels = len(d.dimensions["nVertLevels"])
    bounds = np.linspace(0, len(area), jobs + 1, dtype=int)
    tasks = [
        (path, int(i), int(j), dt, omit, hours) for i, j in itertools.pairwise(bounds)
    ]
    if jobs == 1:
        totals = batch(tasks[0])
    else:
        totals = {}
        with ProcessPoolExecutor(
            jobs, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            for block in pool.map(batch, tasks):
                for k, (unit, values) in block.items():
                    totals.setdefault(k, (unit, np.zeros(8)))[1][:] += values
    seconds = 3600 if hours else dt
    bad = []
    for (hour, key), (unit, v) in totals.items():
        assert np.isfinite(v).all(), key
        change, flux, error, absolute, limit, local, flagged, magnitude = v
        if not key.endswith("_proxy") and absolute > limit:
            bad.append(key)
        print(
            json.dumps(
                {
                    "field": key,
                    "unit": unit,
                    "n": len(area),
                    "levels": levels,
                    "hour": hour,
                    "steps": int(seconds / dt),
                    "dt": dt,
                    "omit": omit,
                    "delta": change,
                    "flux": flux,
                    "residual": error,
                    "absolute": absolute,
                    "screen": limit,
                    "cells_above": int(local),
                    "flagged_signed": flagged,
                    "flagged_absolute": magnitude,
                    "power": error * (2.5e6 if unit == "kg/m2" else 1) / seconds
                    if unit != "kg/(m s)"
                    else None,
                },
                allow_nan=False,
            ),
            flush=True,
        )
    assert not bad, bad


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--dt", type=float, required=True)
    p.add_argument("--omit-surface", action="store_true")
    p.add_argument("--hours", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    assert (
        a.dt > 0 and a.hours >= 0 and a.jobs > 0 and (not a.hours or 3600 % a.dt == 0)
    )
    with tempfile.TemporaryDirectory() as t:
        check(a.input, a.dt, kernel(t), a.omit_surface, a.hours, a.jobs)
