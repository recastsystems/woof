# SPDX-License-Identifier: Apache-2.0
"""A generated rule's passive floating-point pointers keep the element width of the kernel's signature.

The generator keeps a passive pointer's declared type (``const float *lat_cell``) in the tangent and adjoint kernels
while the active arrays take ``AD_REAL``.  The rule table runs a generated rule in binary64 by handing it binary64
copies of its active arrays.

THE BREAKAGE THIS PREVENTS: the table cast EVERY floating-point array to binary64 in that mode, passive ones too, so
a kernel declared ``const float *`` read the eight bytes of each binary64 word as two binary32 words.  On the 120 km
mesh ``reconstruct_winds_v841_f32`` read a wrong latitude and longitude for every one of the 40,962 cells and wrong
reconstruction coefficients, so its binary64 tangent, reverse and forward were all of another geometry (and agreed
with each other, so a tangent-against-difference or transpose check of that rule in binary64 could not see it).

The check runs on the real 120 km mesh (x1.40962, its reconstruction coefficients as the model derives them) with an
edge wind of real size: the rule's binary64 forward against the forecast's own binary32 kernel, its tangent against
the model's reconstruction on the same geometry and against a centred difference, and its transpose in binary64 and
binary32.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

NAME = "reconstruct_winds_v841_f32"
ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / ".." / ".." / "woof" / "hex" / "ad" / "compiled" / "kernels" / "generated"
MESH = "x1.40962"
NLEV = 55
U, EOC, NEOC, COEF, LAT, LON = 4, 5, 6, 7, 8, 9
S_EOC, S_NEOC, S_COEF, S_LAT, S_LON = 10, 11, 12, 13, 14
OX, OY, OZ, OU, OV, INVALID = 15, 16, 17, 18, 19, 20
OUTS = (OX, OY, OZ, OU, OV)
THREADS = 128


# ------------------------------------------------------------------------------------------------ no card needed
def test_every_passive_float_pointer_of_the_manifest_keeps_its_declared_width():
    pytest.importorskip("cupy")
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    seen = 0
    for name, row in manifest.items():
        for arg in row["meta"]["args"]:
            if arg["role"] != "passive_ptr":
                continue
            want = {"float": np.float32, "double": np.float64}.get(arg["type"])
            got = K.passive_dtype(arg)
            if want is None:
                assert got is None, f"{name} {arg['name']}: an integer pointer is passed as it is"
            else:
                seen += 1
                assert got == want, f"{name} {arg['name']}: declared {arg['type']}, passed as {got}"
    assert seen >= 6, "the wind reconstruction's six passive float pointers are in the manifest"


# ------------------------------------------------------------------------------------------------ on the card
@pytest.fixture(scope="module")
def case():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    from woof.hex.ad import rows as R
    try:
        grid = R.find_mesh(MESH)["grid"]
    except R.AdRowError as error:
        pytest.skip(f"the 120 km mesh is not on this machine: {error}")
    from woof.hex.mesh import Mesh
    from woof.hex.rust_geometry import derived_geometry
    mesh = Mesh.from_netcdf(str(grid))
    a = mesh.arrays
    ncells, maxedges = int(mesh.n_cells), int(mesh.max_edges)
    nedges = int(np.asarray(a["latEdge"]).size)
    assert (ncells, nedges) == (40962, 122880)
    coeffs = np.ascontiguousarray(derived_geometry(mesh)["coeffs_reconstruct"], dtype=np.float32)
    eoc = np.ascontiguousarray(np.asarray(a["edgesOnCell"]).reshape(-1), dtype=np.int32)
    neoc = np.ascontiguousarray(a["nEdgesOnCell"], dtype=np.int32)
    lat = np.ascontiguousarray(a["latCell"], dtype=np.float32)
    lon = np.ascontiguousarray(a["lonCell"], dtype=np.float32)
    normals = np.asarray(derived_geometry(mesh)["edgeNormalVectors"], dtype=np.float64)
    late, lone = np.asarray(a["latEdge"], np.float64), np.asarray(a["lonEdge"], np.float64)
    # an edge wind of real size: a westerly jet of 30 m/s at the mid levels over a 10 m/s background, a meridional
    # wave, and a part of a metre a second of noise, each projected on the edge's normal
    rng = np.random.default_rng(20260521)
    east = np.stack([-np.sin(lone), np.cos(lone), np.zeros_like(lone)], axis=1)
    north = np.stack([-np.sin(late) * np.cos(lone), -np.sin(late) * np.sin(lone), np.cos(late)], axis=1)
    en, nn = np.sum(east * normals, axis=1), np.sum(north * normals, axis=1)
    k = np.arange(NLEV)[:, None]
    zonal = 10.0 + 30.0 * np.exp(-((k - 30.0) / 8.0) ** 2) * np.cos(late)[None, :] ** 2
    merid = 8.0 * np.sin(3.0 * lone)[None, :] * np.cos(late)[None, :]
    u = zonal * en[None, :] + merid * nn[None, :] + 0.3 * rng.standard_normal((NLEV, nedges))
    u32 = np.ascontiguousarray(u, dtype=np.float32)
    dev = lambda x: cp.asarray(x)
    arrays = {U: dev(u32), EOC: dev(eoc), NEOC: dev(neoc), COEF: dev(coeffs), LAT: dev(lat), LON: dev(lon),
              S_EOC: dev(eoc.copy()), S_NEOC: dev(neoc.copy()), S_COEF: dev(coeffs.copy()), S_LAT: dev(lat.copy()),
              S_LON: dev(lon.copy())}
    grid_ = ((NLEV * ncells + THREADS - 1) // THREADS,)

    def launch_args():
        outs = {i: cp.zeros((NLEV, ncells), cp.float32) for i in OUTS}
        outs[INVALID] = cp.zeros(1, cp.int32)
        args = [np.int32(NLEV), np.int32(ncells), np.int32(nedges), np.int32(maxedges)]
        args += [arrays[i] for i in range(U, S_LON + 1)]
        args += [outs[i] for i in OUTS] + [outs[INVALID]]
        return tuple(args), outs

    def meta(args):
        specs = []
        for x in args:
            if isinstance(x, cp.ndarray):
                specs.append({"kind": "ndarray", "shape": list(x.shape), "dtype": str(x.dtype)})
            else:
                specs.append({"kind": "scalar", "dtype": type(x).__name__, "value": int(x)})
        return {"grid": list(grid_), "block": [THREADS], "shared_mem": 0, "arg_specs": specs}

    d = {U: np.ascontiguousarray(rng.standard_normal((NLEV, nedges)) * 2.0)}
    w = {i: rng.standard_normal((NLEV, ncells)) for i in OUTS}
    return {"cp": cp, "arrays": arrays, "grid": grid_, "launch_args": launch_args, "meta": meta, "d": d, "w": w,
            "u32": u32, "geometry": dict(edges_on_cell=np.asarray(a["edgesOnCell"]), n_edges_on_cell=neoc,
                                         coeffs_reconstruct=coeffs, lat_cell=lat, lon_cell=lon),
            "ncells": ncells}


def _entry():
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    return K.load_registry()[NAME]


def _inputs(case, shift=None, h=0.0):
    cp = case["cp"]
    args, _ = case["launch_args"]()
    inputs = {i: x for i, x in enumerate(args) if isinstance(x, cp.ndarray)}
    if shift is not None:
        for i, dv in shift.items():
            inputs[i] = inputs[i].astype(cp.float64) + h * cp.asarray(dv)
    return inputs, case["meta"](args)


def _forecast_kernel():
    from woof.hex import cuda_physics_prep_v841 as P
    from woof.hex.cuda_backend.runtime import KernelCache
    return P._kernel(KernelCache(), NAME)


def _rel(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, np.float64) - np.asarray(b, np.float64)) / np.linalg.norm(b))


def test_the_binary64_rule_reads_the_forecast_s_geometry(case):
    """The rule's binary64 forward is the forecast's binary32 kernel on the same arguments, to binary32 rounding."""
    cp = case["cp"]
    args, outs = case["launch_args"]()
    _forecast_kernel()(case["grid"], (THREADS,), args)
    cp.cuda.Stream.null.synchronize()
    assert int(outs[INVALID].get()[0]) == 0, "the forecast kernel refused its own geometry"
    inputs, meta = _inputs(case)
    got = _entry().fwd(inputs, meta, precision="f64")
    for i, label in ((OU, "zonal"), (OV, "meridional"), (OX, "x"), (OY, "y"), (OZ, "z")):
        ref = cp.asnumpy(outs[i])
        assert np.linalg.norm(ref) > 0.0
        err = _rel(cp.asnumpy(got[i]), ref)
        assert err < 1.0e-6, f"{label}: the binary64 rule against the forecast's kernel, relative {err:.3e}"


def _reconstruct(u, geometry):
    """MPAS's reconstruction of cell winds from edge-normal winds (reconstruction.F), in binary64 with numpy: the
    Cartesian sum over each cell's edges, then the zonal and meridional parts at the cell's latitude and longitude.
    Written from the formula, not from the rule: a rule that reads another geometry differs from it by order one."""
    eoc = np.asarray(geometry["edges_on_cell"], np.int64)
    counts = np.asarray(geometry["n_edges_on_cell"], np.int64)
    coef = np.asarray(geometry["coeffs_reconstruct"], np.float64)
    lat = np.asarray(geometry["lat_cell"], np.float64)
    lon = np.asarray(geometry["lon_cell"], np.float64)
    u = np.asarray(u, np.float64)
    xyz = np.zeros((3,) + (u.shape[0], lat.size))
    for slot in range(eoc.shape[1]):
        live = counts > slot
        cells = np.nonzero(live)[0]
        vals = u[:, eoc[cells, slot]]
        for c in range(3):
            xyz[c][:, cells] += coef[cells, slot, c][None, :] * vals
    x, y, z = xyz
    # the kernel takes the cell's cosines and sines with the card's binary32 library (cosf of a binary32 latitude), as
    # the rule does: the same functions here, on the card
    import cupy as cp
    c32 = lambda f, a: cp.asnumpy(f(cp.asarray(a, dtype=cp.float32))).astype(np.float64)
    clat, slat, clon, slon = c32(cp.cos, lat), c32(cp.sin, lat), c32(cp.cos, lon), c32(cp.sin, lon)
    zonal = -x * slon + y * clon
    merid = -(x * clon + y * slon) * slat + z * clat
    return zonal, merid


def test_the_binary64_tangent_is_the_model_s_reconstruction_on_the_real_mesh(case):
    """The rule is linear in the edge wind: its tangent is MPAS's reconstruction of the direction on the same
    geometry (written here in numpy, binary64), and the centred difference of its forward."""
    cp = case["cp"]
    entry = _entry()
    inputs, meta = _inputs(case)
    tl = entry.jvp(inputs, {U: cp.asarray(case["d"][U])}, meta, precision="f64")
    zon, mer = _reconstruct(case["d"][U], case["geometry"])
    # the binary32 geometry is read exactly by both; sums in another order differ by roundings of binary64 (a wrong
    # geometry differs by order one)
    assert _rel(cp.asnumpy(tl[OU]), zon) < 1.0e-9
    assert _rel(cp.asnumpy(tl[OV]), mer) < 1.0e-9
    h = 1.0e-3
    plus = entry.fwd(_inputs(case, case["d"], +h)[0], meta, precision="f64")
    minus = entry.fwd(_inputs(case, case["d"], -h)[0], meta, precision="f64")
    for i in OUTS:
        fd = cp.asnumpy((plus[i] - minus[i]) / (2.0 * h))
        assert _rel(cp.asnumpy(tl[i]), fd) < 1.0e-9


@pytest.mark.parametrize("precision, bar", [("f64", 1.0e-12), ("f32", 2.0e-5)])
def test_the_reverse_is_the_transpose_of_the_tangent_on_the_real_mesh(case, precision, bar):
    cp = case["cp"]
    entry = _entry()
    inputs, meta = _inputs(case)
    tl = entry.jvp(inputs, {U: cp.asarray(case["d"][U])}, meta, precision=precision)
    g = entry.bwd(inputs, {i: cp.asarray(v) for i, v in case["w"].items()}, meta, precision=precision)
    left = sum(float(np.sum(cp.asnumpy(tl[i]).astype(np.float64) * case["w"][i])) for i in OUTS)
    right = float(np.sum(cp.asnumpy(g[U]).astype(np.float64) * case["d"][U]))
    assert left != 0.0
    assert abs(left - right) <= bar * abs(left), f"<w, J d> {left!r} against <J^T w, d> {right!r} ({precision})"
    # and the reverse is of the forecast's geometry: the binary64 reverse equals the binary32 one to its rounding
    if precision == "f64":
        g32 = entry.bwd(inputs, {i: cp.asarray(v, dtype=cp.float32) for i, v in case["w"].items()}, meta)
        assert _rel(cp.asnumpy(g[U]), cp.asnumpy(g32[U])) < 1.0e-5
