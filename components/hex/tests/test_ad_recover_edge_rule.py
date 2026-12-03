# SPDX-License-Identifier: Apache-2.0
"""``recover_edge_f32`` has a generated derivative rule in the compiled engine (woof.hex.ad.compiled).

The coupled gfs_v17 step launches ``recover_edge_f32`` once a step: the density at edges it makes multiplies the
physics' momentum tendency on its way to the dynamics.

THE BREAKAGE THIS PREVENTS: the engine had no rule for the kernel, so the edge density carried no tangent and took
no gradient (the tangent and the adjoint dropped the same term and agreed with each other), and every derivative
door of the gfs_v17 window named ``recover_edge_f32`` as a kernel of the step with no derivative rule.

The rule is generated from the kernel's own text (tools/ad/gen_recover_edge_rule.py).  Its unit check runs on the
real 120 km mesh (x1.40962: its cells on edges and edge lengths), with a density and a momentum of real size:
the tangent against a centred difference of the forward and the transpose, both in binary64, then the rule inside
the engine against the forecast's own binary32 kernel (tangent, reverse with the tape on the card, reverse with host
offload).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

NAME = "recover_edge_f32"
STEM = "mpas_recover_edge"
ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / ".." / ".." / "woof" / "hex" / "ad" / "compiled" / "kernels" / "generated"
TOOL = ROOT / "tools" / "ad" / "gen_recover_edge_rule.py"
MESH = "x1.40962"
NLEV = 55
RHO, RHO_U, DC, DV, COE, OUT_U, OUT_RHO, OUT_KE = 0, 1, 2, 3, 4, 8, 9, 10


def _tool():
    spec = importlib.util.spec_from_file_location("gen_recover_edge_rule", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ no card needed
def test_the_kernel_has_a_generated_rule_in_the_manifest():
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    assert NAME in manifest, f"{NAME} has no derivative rule: the coupled gfs_v17 step's edge density is not carried"
    row = manifest[NAME]
    assert row["stem"] == STEM
    roles = {a["name"]: a["role"] for a in row["meta"]["args"]}
    assert roles["rho"] == "in" and roles["rho_u"] == "in"
    assert roles["normal_velocity"] == roles["rho_edge"] == roles["ke_edge"] == "out"
    for kind in ("tl", "ad"):
        text = (GENERATED / f"{STEM}_{kind}.cu").read_text(encoding="utf-8")
        assert f"void {NAME}_{kind}(" in text
        assert '#include "mpas_ad_helpers.cuh"' in text


def test_the_rule_is_of_the_forward_kernel_as_it_stands():
    """The generated files name the sha256 of the text they were made from; the kernel's text today has it.
    A change to the forward kernel with no regeneration fails here."""
    if not TOOL.exists():
        pytest.skip("the regeneration tool is not in this tree (an installed package)")
    want = hashlib.sha256(_tool().generator_input().encode("utf-8")).hexdigest()
    for kind in ("tl", "ad"):
        head = (GENERATED / f"{STEM}_{kind}.cu").read_text(encoding="utf-8").splitlines()[:4]
        assert any(want in line for line in head), f"{STEM}_{kind}.cu was not generated from today's {NAME}"


def test_the_registry_offers_the_rule():
    pytest.importorskip("cupy")
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    reg = K.load_registry()
    assert NAME in reg
    entry = reg[NAME]
    assert entry.family == "mpas_dycore"
    assert entry.active_in_indices[:2] == [RHO, RHO_U]
    assert entry.active_out_indices == [OUT_U, OUT_RHO, OUT_KE]
    # every edge thread reads two cells' density: the reverse scatters, in the deterministic order
    assert entry.use_deterministic_scatter


# ------------------------------------------------------------------------------------------------ on the card
@pytest.fixture(scope="module")
def case():
    return _build_case()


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
        coe = np.asarray(ds.variables["cellsOnEdge"][:], np.int64) - 1
        dc = np.asarray(ds.variables["dcEdge"][:], np.float64)
        dv = np.asarray(ds.variables["dvEdge"][:], np.float64)
        lat = np.asarray(ds.variables["latCell"][:], np.float64)
        lon = np.asarray(ds.variables["lonCell"][:], np.float64)
        radius = float(getattr(ds, "sphere_radius", 1.0))
    if radius < 1000.0:   # a grid file on the unit sphere: lengths in metres, as the model holds them
        dc, dv = dc * R.EARTH_RADIUS_M, dv * R.EARTH_RADIUS_M
    ncells, nedges = int(lat.size), int(coe.shape[0])
    assert (ncells, nedges) == (40962, 122880)
    rng = np.random.default_rng(20260521)
    # dry density of real size: 1.2 kg m-3 at the surface falling with a 7.5 km scale height over 55 levels to
    # 30 km, with a wave in latitude and longitude and a part of a per cent of noise; momentum of winds to 40 m/s
    z = (np.arange(NLEV) + 0.5) * (30000.0 / NLEV)
    rho = (1.2 * np.exp(-z / 7500.0))[:, None] * (1.0 + 0.03 * np.sin(2 * lat) * np.cos(3 * lon))[None, :]
    rho = rho * (1.0 + 0.003 * rng.standard_normal(rho.shape))
    rho_edge = 0.5 * (rho[:, coe[:, 0]] + rho[:, coe[:, 1]])
    rho_u = rho_edge * 40.0 * rng.uniform(-1.0, 1.0, size=rho_edge.shape)
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    arrays = {
        RHO: f32(rho), RHO_U: f32(rho_u), DC: f32(dc), DV: f32(dv),
        COE: cp.asarray(np.ascontiguousarray(coe.reshape(-1), dtype=np.int32)),
    }
    block = 256
    grid = ((nedges + block - 1) // block,)

    def launch_args(outs=None):
        outs = outs or {i: cp.zeros((NLEV, nedges), cp.float32) for i in (OUT_U, OUT_RHO, OUT_KE)}
        return (arrays[RHO], arrays[RHO_U], arrays[DC], arrays[DV], arrays[COE], np.int32(NLEV), np.int32(ncells),
                np.int32(nedges), outs[OUT_U], outs[OUT_RHO], outs[OUT_KE]), outs

    def meta(args):
        specs = []
        for a in args:
            if isinstance(a, cp.ndarray):
                specs.append({"kind": "ndarray", "shape": list(a.shape), "dtype": str(a.dtype)})
            else:
                specs.append({"kind": "scalar", "dtype": type(a).__name__, "value": int(a)})
        return {"grid": list(grid), "block": [block], "shared_mem": 0, "arg_specs": specs}

    # level-major and contiguous, as every array the engine hands a rule is (a density gathered to edges by a fancy
    # index is not, and a rule reads its memory as it lies)
    d = {RHO: np.ascontiguousarray(0.01 * rho * rng.standard_normal(rho.shape)),
         RHO_U: np.ascontiguousarray(5.0 * rho_edge * rng.standard_normal(rho_u.shape))}
    w = {i: rng.standard_normal((NLEV, nedges)) for i in (OUT_U, OUT_RHO, OUT_KE)}
    w[OUT_KE] *= 1.0e-10   # the kinetic energy is times the edge's area (1e10 m2): weights of the same size as the others
    return {"cp": cp, "arrays": arrays, "grid": grid, "block": (block,), "launch_args": launch_args, "meta": meta,
            "d": d, "w": w, "ncells": ncells, "nedges": nedges, "coe": coe}


def _inputs(case, shift=None, h=0.0):
    """The rule's inputs {argument: card array} with the active ones moved by ``h * shift`` (binary64)."""
    cp = case["cp"]
    args, outs = case["launch_args"]()
    inputs = {i: a for i, a in enumerate(args) if isinstance(a, cp.ndarray)}
    if shift is not None:
        for i, dv in shift.items():
            inputs[i] = inputs[i].astype(cp.float64) + h * cp.asarray(dv)
    return inputs, case["meta"](args)


def _dot(a: dict, b: dict) -> float:
    return float(sum(np.sum(np.asarray(a[i], np.float64) * np.asarray(b[i], np.float64)) for i in a if i in b))


def test_the_tangent_is_the_centred_difference_of_the_forward_on_the_real_mesh(case):
    cp = case["cp"]
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    entry = K.load_registry()[NAME]
    inputs, meta = _inputs(case)
    tangents = {i: cp.asarray(v) for i, v in case["d"].items()}
    tl = {i: cp.asnumpy(v) for i, v in entry.jvp(inputs, tangents, meta, precision="f64").items()}
    assert set(tl) == {OUT_U, OUT_RHO, OUT_KE}
    h = 1.0e-4
    plus = entry.fwd(_inputs(case, case["d"], +h)[0], meta, precision="f64")
    minus = entry.fwd(_inputs(case, case["d"], -h)[0], meta, precision="f64")
    for i, name in ((OUT_U, "normal_velocity"), (OUT_RHO, "rho_edge"), (OUT_KE, "ke_edge")):
        fd = cp.asnumpy((plus[i] - minus[i]) / (2.0 * h))
        assert np.linalg.norm(fd) > 0.0, f"{name}: the forward does not move"
        err = np.linalg.norm(tl[i] - fd) / np.linalg.norm(fd)
        assert err < 1.0e-7, f"{name}: tangent against the centred difference, relative {err:.3e}"
    # the edge density is the mean of its two cells' and nothing else
    coe = case["coe"]
    want = 0.5 * (case["d"][RHO][:, coe[:, 0]] + case["d"][RHO][:, coe[:, 1]])
    assert np.allclose(tl[OUT_RHO], want, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("precision, bar", [("f64", 1.0e-12), ("f32", 2.0e-5)])
def test_the_reverse_is_the_transpose_of_the_tangent_on_the_real_mesh(case, precision, bar):
    cp = case["cp"]
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    entry = K.load_registry()[NAME]
    inputs, meta = _inputs(case)
    tangents = {i: cp.asarray(v) for i, v in case["d"].items()}
    tl = {i: cp.asnumpy(v) for i, v in entry.jvp(inputs, tangents, meta, precision=precision).items()}
    grads = entry.bwd(inputs, {i: cp.asarray(v) for i, v in case["w"].items()}, meta, precision=precision)
    grads = {i: cp.asnumpy(g) for i, g in grads.items()}
    left, right = _dot(case["w"], tl), _dot(grads, case["d"])
    assert left != 0.0
    assert abs(left - right) <= bar * abs(left), f"<w, J d> {left!r} against <J^T w, d> {right!r} ({precision})"


def _forward_kernel():
    from woof.hex import cuda_horizontal as H
    from woof.hex.cuda_backend.runtime import KernelCache
    return KernelCache().raw_kernel(NAME, H._CUDA_SOURCE, module_key="hexcore.cuda_horizontal")


def test_the_engine_carries_the_tangent_of_the_forecast_s_own_launch(case):
    cp = case["cp"]
    from woof.hex.ad.compiled import engine as E
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    kernel = _forward_kernel()
    args, outs = case["launch_args"]()
    entry = K.load_registry()[NAME]
    inputs, meta = _inputs(case)
    want = entry.jvp(inputs, {i: cp.asarray(v) for i, v in case["d"].items()}, meta, precision="f64")
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        for i in (RHO, RHO_U):
            eng.set_tl(case["arrays"][i], cp.asarray(case["d"][i], dtype=cp.float32))
        eng.tl_active = True
        eng.record_cuda_launch(kernel, NAME, case["grid"], case["block"], args, {})
        eng.tl_active = False
        assert NAME not in eng.unhandled_kernels, f"{NAME} ran with no derivative rule"
        for i, name in ((OUT_U, "normal_velocity"), (OUT_RHO, "rho_edge"), (OUT_KE, "ke_edge")):
            assert float(cp.abs(outs[i]).max()) > 0.0, f"{name}: the forward did not run"
            t = eng.tl_view(outs[i], create=False)
            assert t is not None, f"{name} carries no tangent"
            ref = cp.asnumpy(want[i])
            err = np.linalg.norm(cp.asnumpy(t) - ref) / np.linalg.norm(ref)
            assert err < 2.0e-6, f"{name}: the engine's binary32 tangent against the rule in binary64, {err:.3e}"


@pytest.mark.parametrize("offload", [False, True])
def test_the_engine_s_reverse_gives_the_density_and_the_momentum_their_gradient(case, offload, tmp_path):
    cp = case["cp"]
    from woof.hex.ad.compiled import engine as E
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    kernel = _forward_kernel()
    args, outs = case["launch_args"]()
    entry = K.load_registry()[NAME]
    inputs, meta = _inputs(case)
    want = entry.bwd(inputs, {i: cp.asarray(v) for i, v in case["w"].items()}, meta, precision="f64")
    words = (dict(use_fast_gather=True, offload_intermediates=True, offload_inputs=True, offload_dir=str(tmp_path))
             if offload else dict(use_fast_gather=False))
    with E.NativeCompiledAdjointEngine(precision="f32", **words) as eng:
        for i in (DC, DV, COE):
            eng.mark_static(case["arrays"][i])
        handles = eng.protect_state({"rho": case["arrays"][RHO], "rho_u": case["arrays"][RHO_U]})
        eng.active = True
        eng.record_cuda_launch(kernel, NAME, case["grid"], case["block"], args, {})
        eng.active = False
        assert NAME not in eng.unhandled_kernels, f"{NAME} ran with no derivative rule"
        for i in (OUT_U, OUT_RHO, OUT_KE):
            eng.add_grad(outs[i], cp.asarray(case["w"][i]))
        eng.reverse_all()
        for key, i in (("rho", RHO), ("rho_u", RHO_U)):
            g = eng.grad_view(handles[key], create=False)
            assert g is not None, f"{key} got no gradient from the edge fields"
            ref = cp.asnumpy(want[i])
            err = np.linalg.norm(cp.asnumpy(g) - ref) / np.linalg.norm(ref)
            assert err < 2.0e-5, f"{key}: the engine's binary32 reverse against the rule in binary64, {err:.3e}"
