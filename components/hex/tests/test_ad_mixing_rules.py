# SPDX-License-Identifier: Apache-2.0
"""The horizontal-mixing kernels of the forecast's dynamics have generated derivative rules (woof.hex.ad.compiled).

With ``config_horiz_mixing = "2d_smagorinsky"`` (the forecast's own configuration) the dynamics launches the
Smagorinsky eddy viscosity, the second-order filters of momentum, potential temperature and vertical velocity, the
Laplacians of the divergence and vorticity of the filtered momentum and the fourth-order filters
(woof.hex.cuda_horizontal_v841), with the mixing's static scaling and geometry beside them.

THE BREAKAGE THIS PREVENTS: the compiled derivative engine had no rule for any of the nine kernels, so a window of
the forecast's own step carried no derivative of the horizontal mixing (tangent and adjoint dropped the same terms
and agreed with each other), every derivative door of that window named the kernels, and the momentum filter's copy
of the pressure-gradient tendency, made by the horizontal operator outside any kernel, carried no tangent at all.

The rules are generated from the kernels' own text (tools/ad/gen_mixing_rules.py).  Their unit check runs on the real
120 km mesh (x1.40962: its cells, edges and vertices, their lengths and areas) with fields of real size: each rule's
tangent against a centred difference of its forward and its transpose, in binary64, then each rule inside the engine
against the forecast's own binary32 kernel (tangent and reverse).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / ".." / ".." / "woof" / "hex" / "ad" / "compiled" / "kernels" / "generated"
TOOL = ROOT / "tools" / "ad" / "gen_mixing_rules.py"
STEM = "mpas_mixing_v841"
MESH = "x1.40962"
NLEV = 55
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
#: the static kernels of the mixing: their inputs are the mesh alone, so they carry no derivative and need no rule
STATIC = ("mixing_scaling_f32", "w_filter_geometry_v841_f32")
#: w_filter_lap4_v841_f32 adds to rows 1 .. nlev-1 of the vertical-velocity tendency (nlev+1 rows) and leaves its
#: first and last rows as they are: its tangent passes those two rows through, and the rule table names the argument
#: (PARTIAL_INOUT_IDENTITY) so its reverse passes their gradient through as well.  Every row is judged.
LEAVES_END_ROWS = {"w_filter_lap4_v841_f32": (12,)}


def _tool():
    spec = importlib.util.spec_from_file_location("gen_mixing_rules", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ no card needed
def test_each_kernel_has_a_generated_rule_in_the_manifest():
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    missing = [name for name in KERNELS if name not in manifest]
    assert not missing, f"no derivative rule for {missing}: the forecast's horizontal mixing is not carried"
    for name in KERNELS:
        assert manifest[name]["stem"] == STEM
        roles = [a["role"] for a in manifest[name]["meta"]["args"]]
        assert "in" in roles and ("out" in roles or "inout" in roles)
    for kind in ("tl", "ad"):
        text = (GENERATED / f"{STEM}_{kind}.cu").read_text(encoding="utf-8")
        assert '#include "mpas_ad_helpers.cuh"' in text
        for name in KERNELS:
            assert f"void {name}_{kind}(" in text
    # the filters that add to a tendency take it in and out
    for name in ("momentum_filter_seed_v841_f32", "momentum_filter_lap4_v841_f32", "theta_filter_lap4_v841_f32",
                 "w_filter_lap4_v841_f32"):
        args = {a["name"]: a["role"] for a in manifest[name]["meta"]["args"]}
        assert args["tendency"] == "inout", name


def test_the_rules_are_of_the_forward_kernels_as_they_stand():
    """The generated files name the sha256 of the text they were made from; the kernels' text today has it."""
    if not TOOL.exists():
        pytest.skip("the regeneration tool is not in this tree (an installed package)")
    want = hashlib.sha256(_tool().generator_input().encode("utf-8")).hexdigest()
    for kind in ("tl", "ad"):
        head = (GENERATED / f"{STEM}_{kind}.cu").read_text(encoding="utf-8").splitlines()[:4]
        assert any(want in line for line in head), f"{STEM}_{kind}.cu was not generated from today's kernels"


def test_the_registry_offers_the_rules_and_the_static_kernels_need_none():
    pytest.importorskip("cupy")
    from woof.hex.ad.compiled import engine as E
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    reg = K.load_registry()
    for name, places in LEAVES_END_ROWS.items():
        named = [place for place, mode in K.PARTIAL_INOUT_IDENTITY.get(name, ()) if mode == "axis0_endpoints"]
        assert sorted(named) == sorted(places), (
            f"{name} leaves the end rows of argument {places}: its reverse would drop their gradient")
    for name in KERNELS:
        assert name in reg and reg[name].family == "mpas_dycore", name
    for name in STATIC:
        assert name in E.NOOP_KERNELS, f"{name} would be named as a kernel with no derivative rule"
        assert name not in reg


# ------------------------------------------------------------------------------------------------ on the card
def _build_case():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    from woof.hex.ad import rows as R
    try:
        mesh = R.find_mesh(MESH)
    except R.AdRowError as error:
        pytest.skip(f"the 120 km mesh is not on this machine: {error}")
    import netCDF4
    with netCDF4.Dataset(str(mesh["grid"])) as ds:
        get = lambda n, t: np.asarray(ds.variables[n][:], t)
        coe = get("cellsOnEdge", np.int64) - 1
        voe = get("verticesOnEdge", np.int64) - 1
        eoc = get("edgesOnCell", np.int64) - 1
        nec = get("nEdgesOnCell", np.int64)
        eov = get("edgesOnVertex", np.int64) - 1
        dc, dv = get("dcEdge", np.float64), get("dvEdge", np.float64)
        area_c, area_t = get("areaCell", np.float64), get("areaTriangle", np.float64)
        radius = float(getattr(ds, "sphere_radius", 1.0))
    if radius < 1000.0:   # a grid file on the unit sphere: metres, as the model holds them
        s = R.EARTH_RADIUS_M
        dc, dv, area_c, area_t = dc * s, dv * s, area_c * s * s, area_t * s * s
    nc, ne, nv = int(nec.size), int(coe.shape[0]), int(eov.shape[0])
    maxe, vdeg = int(eoc.shape[1]), int(eov.shape[1])
    assert (nc, ne, nv) == (40962, 122880, 81920)
    eoc = np.where(np.arange(maxe)[None, :] < nec[:, None], eoc, 0)
    rng = np.random.default_rng(20260521)
    i32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.int32))
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    geo = {"cells_on_edge": i32(coe.reshape(-1)), "vertices_on_edge": i32(voe.reshape(-1)),
           "edges_on_cell": i32(eoc.reshape(-1)), "n_edges_on_cell": i32(nec),
           "edges_on_vertex": i32(eov.reshape(-1)), "dc_edge": f32(dc), "dv_edge": f32(dv),
           "area_cell": f32(area_c), "area_triangle": f32(area_t)}
    length = 120000.0
    z = (np.arange(NLEV) + 0.5) * (30000.0 / NLEV)
    rho_col = 1.2 * np.exp(-z / 7500.0)
    noise = lambda shape, scale=1.0: scale * rng.standard_normal(shape)
    fields = {
        # fields of real size: winds to tens of m/s, their divergence and vorticity 1e-5 to 1e-4 s-1, an eddy
        # viscosity of 1e4 to 1e5 m2 s-1, theta_m 300 to 600 K, vertical velocity of cm/s
        "normal_velocity": noise((NLEV, ne), 15.0), "tangential_velocity": noise((NLEV, ne), 15.0),
        "rho_edge": rho_col[:, None] * (1.0 + noise((NLEV, ne), 0.01)),
        "divergence": noise((NLEV, nc), 3.0e-5), "vorticity": noise((NLEV, nv), 6.0e-5),
        "kdiff": 5.0e4 * (1.0 + 0.5 * rng.uniform(-1.0, 1.0, (NLEV, nc))),
        "theta_m": (300.0 + 8.0e-3 * z)[:, None] + noise((NLEV, nc), 2.0),
        "vertical_velocity": noise((NLEV + 1, nc), 0.05),
        "delsq_u": noise((NLEV, ne), 1.0e-9), "delsq_divergence": noise((NLEV, nc), 1.0e-14),
        "delsq_vorticity": noise((NLEV, nv), 1.0e-14), "delsq_theta": noise((NLEV, nc), 1.0e-9),
        "delsq_w": noise((NLEV, nc), 1.0e-11),
        "tendency_u": noise((NLEV, ne), 1.0e-3), "tendency_theta": noise((NLEV, nc), 1.0e-3),
        "tendency_w": noise((NLEV + 1, nc), 1.0e-4),
        # deformation weights that give a strain of some 1e-5 s-1, so the eddy viscosity (about 1e3 to 1e4 m2 s-1)
        # stays far under its ceiling (2e5), as in a forecast: at the ceiling the forward has a corner and a
        # difference across it is not a derivative
        "coef": noise((3, nc * maxe), 0.03 / length), "del": 1.0 + 0.1 * rng.uniform(-1.0, 1.0, (2, ne)),
    }
    fields = {k: np.ascontiguousarray(v) for k, v in fields.items()}
    h4 = np.float32(0.05 * length ** 3)
    strain_scale = np.float32((0.125 * length) ** 2)
    ceiling = np.float32(0.01 * length * length / 720.0)
    from woof.hex import cuda_horizontal_v841 as HV
    from woof.hex.cuda_backend.runtime import KernelCache
    cache = KernelCache()
    forward = lambda name: cache.raw_kernel(name, HV._CUDA_SOURCE, module_key="hexcore.cuda_horizontal_v841")
    factors = cp.empty((maxe, nc, 4), dtype=cp.int32)
    forward("w_filter_geometry_v841_f32")(((maxe * nc + 127) // 128,), (128,), (
        geo["edges_on_cell"], geo["n_edges_on_cell"], geo["cells_on_edge"], geo["dc_edge"], geo["dv_edge"],
        geo["area_cell"], np.int32(nc), np.int32(maxe), factors))
    n = lambda v: np.int32(v)
    g, F = geo, {k: f32(v) for k, v in fields.items()}
    coef, dels = F["coef"], F["del"]
    out = lambda *shape: cp.zeros(shape, cp.float32)
    # each kernel: (launch total, its arguments in order, {argument: host tangent source} of the state it takes)
    launches = {
        "smagorinsky_v841_f32": (NLEV * nc, (
            F["normal_velocity"], F["tangential_velocity"], g["edges_on_cell"], g["n_edges_on_cell"], coef[0], coef[1],
            coef[2], strain_scale, ceiling, n(NLEV), n(nc), n(ne), n(maxe), out(NLEV, nc)), (0, 1)),
        "momentum_filter_seed_v841_f32": (ne, (
            F["rho_edge"], F["divergence"], F["vorticity"], F["kdiff"], dels[0], g["cells_on_edge"],
            g["vertices_on_edge"], g["dc_edge"], g["dv_edge"], n(NLEV), n(nc), n(ne), n(nv), out(NLEV, ne),
            F["tendency_u"].copy()), (0, 1, 2, 3, 14)),
        "laplacian_divergence_v841_f32": (nc, (
            F["delsq_u"], g["edges_on_cell"], g["n_edges_on_cell"], g["cells_on_edge"], g["dv_edge"], g["area_cell"],
            n(NLEV), n(nc), n(ne), n(maxe), out(NLEV, nc)), (0,)),
        "laplacian_vorticity_v841_f32": (nv, (
            F["delsq_u"], g["edges_on_vertex"], g["vertices_on_edge"], g["dc_edge"], g["area_triangle"], n(NLEV),
            n(ne), n(nv), n(vdeg), out(NLEV, nv)), (0,)),
        "momentum_filter_lap4_v841_f32": (ne, (
            F["rho_edge"], F["delsq_divergence"], F["delsq_vorticity"], dels[1], g["cells_on_edge"],
            g["vertices_on_edge"], g["dc_edge"], g["dv_edge"], h4, np.float32(10.0), n(NLEV), n(nc), n(ne), n(nv),
            F["tendency_u"].copy()), (0, 1, 2, 14)),
        "theta_filter_lap2_v841_f32": (nc, (
            F["theta_m"], F["rho_edge"], F["kdiff"], dels[0], g["edges_on_cell"], g["n_edges_on_cell"],
            g["cells_on_edge"], g["dc_edge"], g["dv_edge"], g["area_cell"], n(NLEV), n(nc), n(ne), n(maxe),
            out(NLEV, nc), out(NLEV, nc)), (0, 1, 2)),
        "theta_filter_lap4_v841_f32": (nc, (
            F["delsq_theta"], dels[1], g["edges_on_cell"], g["n_edges_on_cell"], g["cells_on_edge"], g["dc_edge"],
            g["dv_edge"], g["area_cell"], h4, n(NLEV), n(nc), n(maxe), F["tendency_theta"].copy()), (0, 12)),
        "w_filter_lap2_v841_f32": (nc, (
            F["vertical_velocity"], F["rho_edge"], F["kdiff"], dels[0], g["edges_on_cell"], g["n_edges_on_cell"],
            g["cells_on_edge"], g["dc_edge"], g["dv_edge"], factors, n(NLEV), n(nc), n(ne), n(maxe), out(NLEV, nc),
            out(NLEV + 1, nc)), (0, 1, 2)),
        "w_filter_lap4_v841_f32": (nc, (
            F["delsq_w"], dels[1], g["edges_on_cell"], g["n_edges_on_cell"], g["cells_on_edge"], g["dc_edge"],
            g["dv_edge"], g["area_cell"], h4, n(NLEV), n(nc), n(maxe), F["tendency_w"].copy()), (0, 12)),
    }
    return {"cp": cp, "launches": launches, "forward": forward, "rng": rng}


@pytest.fixture(scope="module")
def case():
    return _build_case()


def _meta(cp, total, args):
    specs = []
    for a in args:
        if isinstance(a, cp.ndarray):
            specs.append({"kind": "ndarray", "shape": list(a.shape), "dtype": str(a.dtype)})
        elif isinstance(a, (np.floating, float)):
            specs.append({"kind": "scalar", "dtype": type(a).__name__, "value": float(a)})
        else:
            specs.append({"kind": "scalar", "dtype": type(a).__name__, "value": int(a)})
    return {"grid": [(int(total) + 127) // 128], "block": [128], "shared_mem": 0, "arg_specs": specs}


def _setup(case, name):
    """(the rule, its inputs {argument: card array}, meta, host tangents of the state inputs, host output weights)."""
    cp = case["cp"]
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    entry = K.load_registry()[name]
    total, args, state = case["launches"][name]
    args = tuple(a.copy() if isinstance(a, cp.ndarray) and a.dtype == cp.float32 else a for a in args)
    inputs = {i: a for i, a in enumerate(args) if isinstance(a, cp.ndarray)}
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    d = {}
    for i in state:
        x = cp.asnumpy(inputs[i]).astype(np.float64)
        d[i] = np.ascontiguousarray(0.01 * max(float(np.std(x)), 1.0e-30) * rng.standard_normal(x.shape))
    w = {}
    for i in entry.active_out_indices:
        w[i] = np.ascontiguousarray(rng.standard_normal(inputs[i].shape))
    return entry, args, inputs, _meta(cp, total, args), d, w


def _dot(a: dict, b: dict) -> float:
    return float(sum(np.sum(np.asarray(a[i], np.float64) * np.asarray(b[i], np.float64)) for i in a if i in b))


@pytest.mark.parametrize("name", KERNELS)
def test_the_tangent_is_the_centred_difference_of_the_forward_on_the_real_mesh(case, name):
    cp = case["cp"]
    entry, args, inputs, meta, d, w = _setup(case, name)
    tl = entry.jvp(dict(inputs), {i: cp.asarray(v) for i, v in d.items()}, meta, precision="f64")
    h = 1.0e-3

    def moved(sign):
        inp = dict(inputs)
        for i, v in d.items():
            inp[i] = inputs[i].astype(cp.float64) + sign * h * cp.asarray(v)
        return entry.fwd(inp, meta, precision="f64")

    plus, minus = moved(+1.0), moved(-1.0)
    judged = 0
    for i in entry.active_out_indices:
        fd = cp.asnumpy((plus[i] - minus[i]) / (2.0 * h))
        t = cp.asnumpy(tl[i])
        scale = np.linalg.norm(fd)
        assert scale > 0.0, f"{name} output {i}: the forward does not move"
        err = np.linalg.norm(t - fd) / scale
        assert err < 1.0e-6, f"{name} output {i}: tangent against the centred difference, relative {err:.3e}"
        judged += 1
    assert judged == len(entry.active_out_indices) >= 1


@pytest.mark.parametrize("precision, bar", [("f64", 1.0e-11), ("f32", 1.0e-4)])
@pytest.mark.parametrize("name", KERNELS)
def test_the_reverse_is_the_transpose_of_the_tangent_on_the_real_mesh(case, name, precision, bar):
    cp = case["cp"]
    entry, args, inputs, meta, d, w = _setup(case, name)
    tl = {i: cp.asnumpy(v) for i, v in
          entry.jvp(dict(inputs), {i: cp.asarray(v) for i, v in d.items()}, meta, precision=precision).items()}
    grads = entry.bwd(dict(inputs), {i: cp.asarray(v) for i, v in w.items()}, meta, precision=precision)
    grads = {i: cp.asnumpy(g) for i, g in grads.items()}
    left, right = _dot(w, tl), _dot(grads, d)
    size = float(sum(np.sum(np.abs(np.asarray(w[i], np.float64) * np.asarray(tl[i], np.float64))) for i in w))
    assert left != 0.0 and size > 0.0
    assert abs(left - right) <= bar * size, f"{name}: <w, J d> {left!r} against <J^T w, d> {right!r} ({precision})"


@pytest.mark.parametrize("name", KERNELS)
def test_the_engine_carries_the_tangent_and_the_gradient_of_the_forecast_s_own_launch(case, name):
    cp = case["cp"]
    from woof.hex.ad.compiled import engine as E
    kernel = case["forward"](name)
    entry, args, inputs, meta, d, w = _setup(case, name)
    grid, block = tuple(meta["grid"]), tuple(meta["block"])
    want_t = entry.jvp(dict(inputs), {i: cp.asarray(v) for i, v in d.items()}, meta, precision="f64")
    want_g = entry.bwd(dict(inputs), {i: cp.asarray(v) for i, v in w.items()}, meta, precision="f64")
    before = {i: a.copy() for i, a in inputs.items() if a.dtype == cp.float32}

    def fresh():
        for i, a in before.items():
            inputs[i][...] = a

    # the tangent: the engine's rule beside the forecast's own launch
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        for i, v in d.items():
            eng.set_tl(args[i], cp.asarray(v, dtype=cp.float32))
        eng.tl_active = True
        eng.record_cuda_launch(kernel, name, grid, block, args, {})
        eng.tl_active = False
        assert name not in eng.unhandled_kernels, f"{name} ran with no derivative rule"
        for i in entry.active_out_indices:
            t = eng.tl_view(args[i], create=False)
            assert t is not None, f"{name} output {i} carries no tangent"
            ref = cp.asnumpy(want_t[i])
            err = np.linalg.norm(cp.asnumpy(t) - ref) / np.linalg.norm(ref)
            assert err < 1.0e-4, f"{name} output {i}: the engine's binary32 tangent against the rule in binary64, {err:.3e}"
    # the reverse: the state inputs take the gradient of the outputs
    fresh()
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        for i, a in inputs.items():
            if i not in d and i not in entry.active_out_indices:
                eng.mark_static(a)
        handles = eng.protect_state({str(i): args[i] for i in d})
        eng.active = True
        eng.record_cuda_launch(kernel, name, grid, block, args, {})
        eng.active = False
        assert name not in eng.unhandled_kernels, f"{name} ran with no derivative rule"
        for i in entry.active_out_indices:
            eng.add_grad(args[i], cp.asarray(w[i]))
        eng.reverse_all()
        for i in d:
            g = eng.grad_view(handles[str(i)], create=False)
            assert g is not None, f"{name} argument {i} got no gradient"
            ref = cp.asnumpy(want_g[i])
            err = np.linalg.norm(cp.asnumpy(g) - ref) / np.linalg.norm(ref)
            assert err < 1.0e-3, f"{name} argument {i}: the engine's binary32 reverse against the rule in binary64, {err:.3e}"


def test_a_copy_made_by_the_horizontal_operator_carries_its_tangent_and_gradient():
    """The momentum filter starts from a copy of the pressure-gradient tendency that the horizontal operator makes
    with its own array module, outside any kernel: inside ``observing`` that module is observed as the dycore's is,
    so the copy carries the tangent and hands the gradient back."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    from types import SimpleNamespace
    from woof.hex.ad.compiled import engine as E
    horizontal = SimpleNamespace(cp=cp)
    dycore = SimpleNamespace(cp=cp, horizontal=horizontal)
    cache = E.ObservingKernelCache()
    x = cp.asarray(np.arange(12, dtype=np.float32).reshape(3, 4))
    dx = cp.asarray(np.linspace(1.0, 2.0, 12, dtype=np.float32).reshape(3, 4))
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        eng.set_tl(x, dx)
        with E.observing(dycore, cache, eng):
            eng.tl_active = True
            y = horizontal.cp.array(x, copy=True)
            eng.tl_active = False
        t = eng.tl_view(y, create=False)
        assert t is not None, "the horizontal operator's copy carries no tangent"
        np.testing.assert_array_equal(cp.asnumpy(t), cp.asnumpy(dx))
    assert horizontal.cp is cp and dycore.cp is cp, "the observation left its proxy on the dycore"
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        handle = eng.protect_state({"x": x})["x"]
        with E.observing(dycore, cache, eng):
            eng.active = True
            y = horizontal.cp.array(x, copy=True)
            eng.active = False
        wy = cp.asarray(np.linspace(-1.0, 1.0, 12).reshape(3, 4))
        eng.add_grad(y, wy)
        eng.reverse_all()
        g = eng.grad_view(handle, create=False)
        assert g is not None, "the copy handed no gradient back"
        np.testing.assert_allclose(cp.asnumpy(g), cp.asnumpy(wy), rtol=1e-6)
