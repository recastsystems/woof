# SPDX-License-Identifier: Apache-2.0
"""The nine tape-free reverses of the horizontal mixing (mpas_mixing_fast_gather_ad.cu, GPU tier).

``woof.hex.ad.compiled.kernels.mpas_v841_fast_gather.dispatch_fast_gather_bwd`` runs the reverse of each mixing kernel
of the dynamics (the Smagorinsky viscosity, the second- and fourth-order filters of momentum, potential temperature
and vertical velocity, the Laplacians of divergence and vorticity) as gathers with no tape. Each of the 9 kernels is
read on 2 meshes in 2 gradient types, 36 cases:

- the mesh: a small synthetic one built to reach every edge case (an edge whose two cells are one cell, an edge
  whose two vertices are one vertex, the -1 sentinel of edgesOnVertex, a cell whose strain is 0, the viscosity at and
  over its ceiling, the vertical velocity's nlev+1 rows), and the real 120 km mesh x1.40962 (its connectivity,
  lengths and areas; 8 levels);
- the type: binary64 gradients (bar 1e-12) and binary32 gradients (bar 1e-6).

Each case holds: the reverse is the transpose of the registry's tangent, <TL(dx), dy> = <dx, AD(dy)>; it equals the
taped reverse of the same kernel (on the synthetic mesh, and in binary32 on the real one); two launches give the
same words; a zero seed gives exactly zero; and for the two-output kernels each output's seed alone is transposed
too (binary64, synthetic mesh). A last test compiles the binary32 module for compute capability 12.0 and finds no
binary64 instruction in it.

THE BREAKAGE THIS PREVENTS: the gather reverses replaced taped rules that had their own transpose tests; a gather
that drops one incidence (a degenerate edge, a sentinel vertex), an endpoint row of the vertical velocity, or a
clamped viscosity branch is still a fast reverse, and only a dot test on those cases sees it. Written from the
script that first ran these checks (36 of 36 on one RTX 5090, 2 Dec 2026).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

KERNELS = (
    "smagorinsky_v841_f32",
    "momentum_filter_seed_v841_f32",
    "laplacian_divergence_v841_f32",
    "laplacian_vorticity_v841_f32",
    "momentum_filter_lap4_v841_f32",
    "theta_filter_lap2_v841_f32",
    "theta_filter_lap4_v841_f32",
    "w_filter_lap2_v841_f32",
    "w_filter_lap4_v841_f32",
)
MESHES = ("synthetic", "x1.40962")
PRECISIONS = (("f64", 1e-12), ("f32", 1e-6))
REAL_NLEV = 8


def _have_card() -> bool:
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _synthetic_mesh(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    ncells, nedges, nvertices, max_edges, vdeg, nlev = 37, 111, 74, 7, 3, 7
    cells_on_edge = rng.integers(0, ncells, size=(nedges, 2), dtype=np.int32)
    cells_on_edge[0, 1] = cells_on_edge[0, 0]          # an edge whose two cells are one cell (edges 0 and 5)
    cells_on_edge[5, 1] = cells_on_edge[5, 0]
    vertices_on_edge = rng.integers(0, nvertices, size=(nedges, 2), dtype=np.int32)
    vertices_on_edge[2, 1] = vertices_on_edge[2, 0]    # an edge whose two vertices are one vertex (edge 2)
    n_edges_on_cell = rng.integers(4, max_edges + 1, size=(ncells,), dtype=np.int32)
    edges_on_cell = np.zeros((ncells, max_edges), dtype=np.int32)
    for c in range(ncells):
        cnt = int(n_edges_on_cell[c])
        edges_on_cell[c, :cnt] = rng.integers(0, nedges, size=cnt, dtype=np.int32)
    edges_on_cell[cells_on_edge[0, 0], 0] = 0
    edges_on_cell[cells_on_edge[5, 0], 0] = 5
    edges_on_vertex = rng.integers(0, nedges, size=(nvertices, vdeg), dtype=np.int32)
    edges_on_vertex[0, 2] = -1                         # the sentinel
    edges_on_vertex[7, 1] = -1
    edges_on_vertex[13, 0] = -1
    edges_on_vertex[vertices_on_edge[2, 0], 0] = 2
    dc_edge = rng.uniform(50000.0, 150000.0, size=(nedges,)).astype(np.float32)
    dv_edge = rng.uniform(20000.0, 100000.0, size=(nedges,)).astype(np.float32)
    dv_edge[3] = dc_edge[3] * np.float32(0.1)          # the 1/dv > 4/dc clamp
    dv_edge[9] = dc_edge[9] * np.float32(0.05)
    return dict(
        name="synthetic", ncells=ncells, nedges=nedges, nvertices=nvertices, max_edges=max_edges, vdeg=vdeg,
        nlev=nlev, cells_on_edge=cells_on_edge, vertices_on_edge=vertices_on_edge, edges_on_cell=edges_on_cell,
        n_edges_on_cell=n_edges_on_cell, edges_on_vertex=edges_on_vertex, dc_edge=dc_edge, dv_edge=dv_edge,
        area_cell=rng.uniform(5e9, 2e10, size=(ncells,)).astype(np.float32),
        area_triangle=rng.uniform(2e9, 1e10, size=(nvertices,)).astype(np.float32),
        rng=rng)


def _real_mesh() -> dict:
    from woof.hex.ad import rows as R
    try:
        mesh = R.find_mesh("x1.40962")
    except R.AdRowError as error:
        pytest.skip(f"the 120 km mesh is not on this machine: {error}")
    import netCDF4
    with netCDF4.Dataset(str(mesh["grid"])) as ds:
        get = lambda n, t: np.asarray(ds.variables[n][:], t)
        cells_on_edge = get("cellsOnEdge", np.int32) - 1
        vertices_on_edge = get("verticesOnEdge", np.int32) - 1
        edges_on_cell = get("edgesOnCell", np.int32) - 1
        n_edges_on_cell = get("nEdgesOnCell", np.int32)
        edges_on_vertex = get("edgesOnVertex", np.int32) - 1
        dc, dv = get("dcEdge", np.float64), get("dvEdge", np.float64)
        area_c, area_t = get("areaCell", np.float64), get("areaTriangle", np.float64)
        radius = float(getattr(ds, "sphere_radius", 1.0))
    if radius < 1000.0:   # a grid file on the unit sphere: metres, as the model holds them
        s = R.EARTH_RADIUS_M
        dc, dv, area_c, area_t = dc * s, dv * s, area_c * s * s, area_t * s * s
    ncells, max_edges = edges_on_cell.shape
    nvertices, vdeg = edges_on_vertex.shape
    return dict(
        name="x1.40962", ncells=ncells, nedges=cells_on_edge.shape[0], nvertices=nvertices, max_edges=max_edges,
        vdeg=vdeg, nlev=REAL_NLEV, cells_on_edge=cells_on_edge, vertices_on_edge=vertices_on_edge,
        edges_on_cell=edges_on_cell, n_edges_on_cell=n_edges_on_cell, edges_on_vertex=edges_on_vertex,
        dc_edge=dc.astype(np.float32), dv_edge=dv.astype(np.float32), area_cell=area_c.astype(np.float32),
        area_triangle=area_t.astype(np.float32), rng=np.random.default_rng(120))


def _device_mesh(host: dict) -> dict:
    rng = host["rng"]
    ne, nc, me = host["nedges"], host["ncells"], host["max_edges"]
    lo, hi = (0.1, 2.0) if host["name"] == "synthetic" else (0.5, 1.5)
    mesh = {k: (cp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in host.items() if k != "rng"}
    mesh["del2"] = cp.asarray(rng.uniform(lo, hi, size=(ne,)).astype(np.float32))
    mesh["del4"] = cp.asarray(rng.uniform(lo, hi, size=(ne,)).astype(np.float32))
    for k in ("coef_c2", "coef_s2", "coef_cs"):
        mesh[k] = cp.asarray(rng.normal(0.0, 1e-5, size=(nc, me)).astype(np.float32))
    return mesh


def _w_factors(mesh: dict):
    """The packed (edge, cell0, cell1, factor bits) table the w filters read, as the forecast builds it."""
    eoc, neoc = cp.asnumpy(mesh["edges_on_cell"]), cp.asnumpy(mesh["n_edges_on_cell"])
    coe, dc = cp.asnumpy(mesh["cells_on_edge"]), cp.asnumpy(mesh["dc_edge"])
    dv, ac = cp.asnumpy(mesh["dv_edge"]), cp.asnumpy(mesh["area_cell"])
    nc, me = mesh["ncells"], mesh["max_edges"]
    factors = np.zeros((me, nc, 4), dtype=np.int32)
    for c in range(nc):
        for s in range(int(neoc[c])):
            e = int(eoc[c, s])
            c0, c1 = int(coe[e, 0]), int(coe[e, 1])
            sgn = np.float32(1.0) if c0 == c else np.float32(-1.0)
            fac = np.float32(0.5) * (np.float32(1.0) / ac[c]) * sgn * dv[e] * (np.float32(1.0) / dc[e])
            factors[s, c] = (e, c0, c1, fac.view(np.int32))
    return cp.asarray(factors.reshape(me * nc, 4))


def _cases(mesh: dict) -> dict:
    """Each kernel's launch: (grid, block, arguments, active inputs, active outputs)."""
    rng = np.random.default_rng(20261202)
    nc, ne, nv, nl, me, vd = (mesh[k] for k in ("ncells", "nedges", "nvertices", "nlev", "max_edges", "vdeg"))
    f32 = lambda a: cp.asarray(a.astype(np.float32))
    u, v = rng.normal(0.0, 10.0, size=(nl, ne)), rng.normal(0.0, 10.0, size=(nl, ne))
    if mesh["name"] == "synthetic":       # cell 0 at level 0 has strain 0: every edge of it still
        eoc, neoc = cp.asnumpy(mesh["edges_on_cell"]), cp.asnumpy(mesh["n_edges_on_cell"])
        for s in range(int(neoc[0])):
            u[0, int(eoc[0, s])] = v[0, int(eoc[0, s])] = 0.0
    u, v = f32(u), f32(v)
    rho_e = f32(rng.uniform(0.5, 1.3, size=(nl, ne)))
    div, vort = f32(rng.normal(0.0, 1e-4, size=(nl, nc))), f32(rng.normal(0.0, 1e-4, size=(nl, nv)))
    kdiff = f32(rng.uniform(1e2, 1e5, size=(nl, nc)))
    delsq_u = f32(rng.normal(0.0, 1e-8, size=(nl, ne)))
    delsq_div, delsq_vort = f32(rng.normal(0.0, 1e-12, size=(nl, nc))), f32(rng.normal(0.0, 1e-12, size=(nl, nv)))
    tend_u = f32(rng.normal(0.0, 1e-3, size=(nl, ne)))
    theta_m = f32(rng.uniform(280.0, 350.0, size=(nl, nc)))
    delsq_th, tend_th = f32(rng.normal(0.0, 1e-6, size=(nl, nc))), f32(rng.normal(0.0, 1e-3, size=(nl, nc)))
    w = f32(rng.normal(0.0, 2.0, size=(nl + 1, nc)))            # nlev+1 rows: the untouched ends are read too
    delsq_w, tend_w = f32(rng.normal(0.0, 1e-6, size=(nl + 1, nc))), f32(rng.normal(0.0, 1e-3, size=(nl + 1, nc)))
    strain_scale, ceiling = np.float32(1e8), np.float32(500.0)  # about half the cells clamped at the ceiling
    h4, div_factor, b = np.float32(1e11), np.float32(1.0), 128
    g_cell, g_edge, g_vtx = ((nl * nc + b - 1) // b,), ((ne + b - 1) // b,), ((nv + b - 1) // b,)
    g_w4 = (((nl - 1) * nc + b - 1) // b,)
    i32 = np.int32
    m = mesh
    return {
        "smagorinsky_v841_f32": (g_cell, (b,), [u, v, m["edges_on_cell"], m["n_edges_on_cell"], m["coef_c2"],
            m["coef_s2"], m["coef_cs"], strain_scale, ceiling, i32(nl), i32(nc), i32(ne), i32(me),
            cp.zeros((nl, nc), dtype=cp.float32)], [0, 1], [13]),
        "momentum_filter_seed_v841_f32": (g_edge, (b,), [rho_e, div, vort, kdiff, m["del2"], m["cells_on_edge"],
            m["vertices_on_edge"], m["dc_edge"], m["dv_edge"], i32(nl), i32(nc), i32(ne), i32(nv),
            cp.zeros((nl, ne), dtype=cp.float32), tend_u.copy()], [0, 1, 2, 3, 14], [13, 14]),
        "laplacian_divergence_v841_f32": (g_cell, (b,), [delsq_u, m["edges_on_cell"], m["n_edges_on_cell"],
            m["cells_on_edge"], m["dv_edge"], m["area_cell"], i32(nl), i32(nc), i32(ne), i32(me),
            cp.zeros((nl, nc), dtype=cp.float32)], [0], [10]),
        "laplacian_vorticity_v841_f32": (g_vtx, (b,), [delsq_u, m["edges_on_vertex"], m["vertices_on_edge"],
            m["dc_edge"], m["area_triangle"], i32(nl), i32(ne), i32(nv), i32(vd),
            cp.zeros((nl, nv), dtype=cp.float32)], [0], [9]),
        "momentum_filter_lap4_v841_f32": (g_edge, (b,), [rho_e, delsq_div, delsq_vort, m["del4"],
            m["cells_on_edge"], m["vertices_on_edge"], m["dc_edge"], m["dv_edge"], h4, div_factor, i32(nl),
            i32(nc), i32(ne), i32(nv), tend_u.copy()], [0, 1, 2, 14], [14]),
        "theta_filter_lap2_v841_f32": (g_cell, (b,), [theta_m, rho_e, kdiff, m["del2"], m["edges_on_cell"],
            m["n_edges_on_cell"], m["cells_on_edge"], m["dc_edge"], m["dv_edge"], m["area_cell"], i32(nl), i32(nc),
            i32(ne), i32(me), cp.zeros((nl, nc), dtype=cp.float32), cp.zeros((nl, nc), dtype=cp.float32)],
            [0, 1, 2], [14, 15]),
        "theta_filter_lap4_v841_f32": (g_cell, (b,), [delsq_th, m["del4"], m["edges_on_cell"], m["n_edges_on_cell"],
            m["cells_on_edge"], m["dc_edge"], m["dv_edge"], m["area_cell"], h4, i32(nl), i32(nc), i32(me),
            tend_th.copy()], [0, 12], [12]),
        "w_filter_lap2_v841_f32": (g_cell, (b,), [w, rho_e, kdiff, m["del2"], m["edges_on_cell"],
            m["n_edges_on_cell"], m["cells_on_edge"], m["dc_edge"], m["dv_edge"], _w_factors(m), i32(nl), i32(nc),
            i32(ne), i32(me), cp.zeros((nl + 1, nc), dtype=cp.float32), cp.zeros((nl + 1, nc), dtype=cp.float32)],
            [0, 1, 2], [14, 15]),
        "w_filter_lap4_v841_f32": (g_w4, (b,), [delsq_w, m["del4"], m["edges_on_cell"], m["n_edges_on_cell"],
            m["cells_on_edge"], m["dc_edge"], m["dv_edge"], m["area_cell"], h4, i32(nl), i32(nc), i32(me),
            tend_w.copy()], [0, 12], [12]),
    }


_MESHES: dict = {}


def _mesh_and_cases(name: str):
    if not _have_card():
        pytest.skip("no CUDA card")
    if name not in _MESHES:
        from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg
        mesh = _device_mesh(_synthetic_mesh() if name == "synthetic" else _real_mesh())
        _MESHES[name] = (mesh, _cases(mesh), fg.MeshTransposeCache())
    return _MESHES[name]


def _meta(grid, block, kargs) -> dict:
    specs = []
    for a in kargs:
        if isinstance(a, cp.ndarray):
            specs.append({"kind": "ndarray", "dtype": str(a.dtype), "shape": list(a.shape)})
        elif isinstance(a, (np.floating, float)):
            specs.append({"kind": "scalar", "dtype": "float32", "value": float(a)})
        else:
            specs.append({"kind": "scalar", "dtype": "int32", "value": int(a)})
    return {"grid": grid, "block": block, "arg_specs": specs}


def _fast(kname, kargs, cots, mesh_cache, grad_dtype) -> dict:
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg
    grads: dict[int, cp.ndarray] = {}

    def grad_view(arr, create=True):
        pid = int(arr.data.ptr)
        if pid not in grads and create:
            grads[pid] = cp.zeros(arr.shape, dtype=grad_dtype)
        return grads.get(pid)

    def add_grad(arr, val):
        grad_view(arr)[...] += val.astype(grad_dtype, copy=False)

    ok = fg.dispatch_fast_gather_bwd(kname, kargs, cots, add_grad, grad_view, mesh_cache=mesh_cache,
                                     grad_dtype=grad_dtype,
                                     primal_precision="f64" if grad_dtype == cp.float64 else "f32",
                                     assume_geometry_static=True)
    assert ok, f"dispatch_fast_gather_bwd has no gather reverse for {kname}"
    return {i: grads[int(a.data.ptr)] for i, a in enumerate(kargs)
            if isinstance(a, cp.ndarray) and int(a.data.ptr) in grads}


def _vdot(a, b) -> float:
    return float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64)))


@pytest.mark.parametrize("precision, bar", PRECISIONS, ids=[p for p, _ in PRECISIONS])
@pytest.mark.parametrize("kname", KERNELS)
@pytest.mark.parametrize("mesh_name", MESHES)
def test_the_gather_reverse_is_the_transpose_and_the_taped_reverse(mesh_name, kname, precision, bar):
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as mda
    mesh, cases, mesh_cache = _mesh_and_cases(mesh_name)
    grid, block, kargs, active_in, active_out = cases[kname]
    entry = mda.load_registry()[kname]
    meta = _meta(grid, block, kargs)
    inputs = {i: a for i, a in enumerate(kargs) if isinstance(a, cp.ndarray)}
    gdtype = cp.float64 if precision == "f64" else cp.float32
    seed = int.from_bytes(hashlib.sha256(f"{mesh_name}/{kname}/{precision}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    dxs = {i: cp.asarray(rng.normal(0.0, 1.0, size=kargs[i].shape), dtype=gdtype) for i in active_in}
    dys = {o: cp.asarray(rng.normal(0.0, 1.0, size=kargs[o].shape), dtype=gdtype) for o in active_out}

    tl = entry.jvp(inputs, dxs, meta, precision=precision)
    lhs = sum(_vdot(tl[o], dys[o]) for o in active_out)
    g1 = _fast(kname, kargs, dys, mesh_cache, gdtype)
    g2 = _fast(kname, kargs, dys, mesh_cache, gdtype)
    rhs = sum(_vdot(dxs[i], g1[i]) for i in active_in if i in g1)
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    assert rel <= bar, f"{kname} {precision} on {mesh_name}: <TL dx, dy> {lhs!r} against <dx, AD dy> {rhs!r}"

    word = cp.uint64 if precision == "f64" else cp.uint32
    differing = sum(int(cp.sum(g1[i].view(word) != g2[i].view(word))) for i in active_in)
    assert differing == 0, f"two launches differ in {differing} words"

    gz = _fast(kname, kargs, {o: cp.zeros_like(dys[o]) for o in active_out}, mesh_cache, gdtype)
    assert max(float(cp.max(cp.abs(gz[i]))) for i in active_in) == 0.0, "a zero seed gave a nonzero gradient"

    if mesh_name == "synthetic" or precision == "f32":
        try:
            tape = entry.bwd(inputs, dys, meta, precision=precision)
        except cp.cuda.memory.OutOfMemoryError as error:
            mda.clear_tape_pool()
            cp.get_default_memory_pool().free_all_blocks()
            if mesh_name == "synthetic":
                raise
            # the taped reverse of the whole 120 km mesh keeps 24 to 40 GB; it is the comparison, not what ships
            pytest.skip(f"the transpose holds on {mesh_name}; its taped reverse does not fit this card: {error}")
        try:
            for i in active_in:
                a, t = g1[i].astype(cp.float64), tape[i].astype(cp.float64)
                if kname == "w_filter_lap4_v841_f32" and i == 12:
                    # the taped reverse launches rows 1 .. nlev-1; the gather passes the two end rows through
                    assert float(cp.max(cp.abs(a[0] - dys[12][0].astype(cp.float64)))) == 0.0
                    assert float(cp.max(cp.abs(a[-1] - dys[12][-1].astype(cp.float64)))) == 0.0
                    a, t = a[1:-1], t[1:-1]
                err = float(cp.linalg.norm(a - t)) / max(float(cp.linalg.norm(t)), 1e-30)
                assert err <= bar, f"{kname} {precision} on {mesh_name}: argument {i} off the taped reverse by {err:.2e}"
        finally:
            mda.clear_tape_pool()
            cp.get_default_memory_pool().free_all_blocks()

    if len(active_out) == 2 and precision == "f64" and mesh_name == "synthetic":
        for only in active_out:
            sub = _fast(kname, kargs, {only: dys[only]}, mesh_cache, gdtype)
            s_lhs = _vdot(tl[only], dys[only])
            s_rhs = sum(_vdot(dxs[i], sub[i]) for i in active_in if i in sub)
            assert abs(s_lhs - s_rhs) / max(abs(s_lhs), abs(s_rhs), 1e-30) <= bar, f"seed on output {only} alone"


def test_the_binary32_module_has_no_binary64_instruction():
    if not _have_card():
        pytest.skip("no CUDA card")
    from cupy.cuda import nvrtc
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg
    src = (Path(fg.AD_DIR) / "mpas_mixing_fast_gather_ad.cu").read_text(encoding="utf-8")
    prog = nvrtc.createProgram(src, "mpas_mixing_fast_gather_ad.cu", (), ())
    try:
        nvrtc.compileProgram(prog, ("--std=c++17", "--fmad=true", "-DGRAD_T=float", "-DGRAD_F32=1",
                                    "--gpu-architecture=compute_120"))
        ptx = nvrtc.getPTX(prog).decode("utf-8", errors="ignore")
    finally:
        nvrtc.destroyProgram(prog)
    f64 = [ln.strip() for ln in ptx.splitlines()
           if ".f64" in ln and not ln.strip().startswith(("//", "."))]
    assert not f64, f"{len(f64)} binary64 instructions in the binary32 module: {f64[:5]}"
    assert len(re.findall(r"\.visible \.entry ", ptx)) >= len(KERNELS)
