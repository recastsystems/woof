# SPDX-License-Identifier: Apache-2.0
"""The switches inside the horizontal mixing's generated derivative rules, checked and counted on the real mesh.

Of the mixing kernels the forecast's dynamics launches with ``config_horiz_mixing = "2d_smagorinsky"``
(woof.hex.cuda_horizontal_v841), one has switches that depend on the state: ``smagorinsky_v841_f32`` caps the eddy
viscosity at a ceiling (``mpas_min``) and takes the strain as a square root, which is zero in a fluid at rest.  The
others are linear in the state: the momentum filter's ``mpas_min(1/dvEdge, 4/dcEdge)`` and the scaling of
``mixing_scaling_f32`` are of the mesh alone.

THE BREAKAGE THIS PREVENTS: a rule that carried the strain's derivative through the ceiling, or a NaN out of the square
root at rest, would hand the momentum, potential-temperature and vertical-velocity filters the derivative of an eddy
viscosity the forecast did not use, in the tangent and in the gradient alike, and no check of the two against each
other would see it.  And a state input added to the static scaling while the engine lists it as carrying no derivative
would drop that derivative with no kernel named.

The rule is generated (tools/ad/gen_mixing_rules.py) and takes the generator's standing switch rules: under the
ceiling the strain's derivative, on it zero, zero where the strain is zero.  This file checks each on the 120 km
mesh's own deformation weights (woof.hex.mixing_v841), with the forecast's own strain scale and ceiling, and counts the
words on each side: winds made rougher with height until the upper levels sit on the ceiling, the lowest level at
rest; and, when ``WOOF_HEX_COMPILED_INIT`` names a start file, that start's own winds.  Each member prints its
counts on a line that starts ``MIXSWITCH`` (run with ``-s`` to read them).
"""
from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

KERNEL = "smagorinsky_v841_f32"
STATIC = "mixing_scaling_f32"
MESH = "x1.40962"
NLEV = 55
DT = 720.0                      # the 120 km row's step, which sets the ceiling
SMAGORINSKY_COEF = 0.125        # the forecast configuration's config_smagorinsky_coef
START_ENV = "WOOF_HEX_COMPILED_INIT"
NORMAL, TANGENTIAL, CEILING, OUT = 0, 1, 8, 13   # places in the kernel's argument list
STATE = (NORMAL, TANGENTIAL)
STEP = 1.0e-3                   # the step that tells which side of the ceiling a word is on
FINE = 1.0e-5                   # the centred difference's step: the strain is a root, sharply curved where it is small
BAND = 1.0e-4                   # binary32 and binary64 may put a word this near the ceiling on different sides


def _package_text(name: str) -> str:
    spec = importlib.util.find_spec("woof.hex")
    return (Path(list(spec.submodule_search_locations)[0]) / name).read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ no card needed
def test_the_static_scaling_reads_the_mesh_alone():
    """``mixing_scaling_f32`` is listed as carrying no derivative: every float it reads is the mesh's."""
    text = _package_text("cuda_horizontal.py")
    head = text[text.index(f"void {STATIC}("):]
    words = [w.strip() for w in head[head.index("(") + 1:head.index(")")].split(",")]
    read = [w.split()[-1].lstrip("*") for w in words if w.startswith("const") and "*" in w]
    written = [w.split()[-1].lstrip("*") for w in words if not w.startswith("const")]
    assert read == ["cells_on_edge", "mesh_density"], f"{STATIC} reads {read}: a state input needs a derivative rule"
    assert written == ["del2", "del4"]
    launches = 0
    for name in ("cuda_horizontal.py", "cuda_horizontal_v841.py", "cuda_horizontal_rrfs.py", "cuda_driver.py"):
        body = _package_text(name)
        at = body.find(STATIC)
        while at >= 0:
            if "_launch(" in body[max(0, at - 48):at]:
                call = body[at:at + 480]
                call = call[:call.index("del4")] if "del4" in call else call
                assert "mesh.cells_on_edge" in call and "mesh.mesh_density" in call, \
                    f"{name}: a launch of {STATIC} is not handed the mesh's own arrays"
                launches += 1
            at = body.find(STATIC, at + 1)
    assert launches >= 2, "no launch of the static scaling was found to read"


# ------------------------------------------------------------------------------------------------ on the card
def _card():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


def _geometry(cp, path) -> dict:
    """A mesh file's cells and edges, its own deformation weights (1/m) and its nominal cell distance (m)."""
    import netCDF4
    from woof.hex.ad import rows as R
    from woof.hex.mesh import Mesh
    from woof.hex.mixing_v841 import initialize_deformation_weights_v841 as weights_of
    with netCDF4.Dataset(str(path)) as ds:
        timed = frozenset(n for n, v in ds.variables.items() if "Time" in v.dimensions)
        get = lambda n, t: np.asarray(ds.variables[n][:], t)
        eoc = get("edgesOnCell", np.int64) - 1
        nec = get("nEdgesOnCell", np.int64)
        angle, lat = get("angleEdge", np.float64), get("latEdge", np.float64)
        ne = int(ds.dimensions["nEdges"].size)
    mesh = Mesh.from_netcdf(path, exclude_variables=timed)
    radius = float(mesh.attrs["sphere_radius"])
    scale = R.EARTH_RADIUS_M if radius < 1000.0 else 1.0   # a grid file on the unit sphere: metres, as the model holds
    weights = getattr(weights_of, "__wrapped__", weights_of)(mesh, dtype=np.float32)   # computed here, no stored copy
    nc, maxe = int(nec.size), int(eoc.shape[1])
    eoc = np.where(np.arange(maxe)[None, :] < nec[:, None], eoc, 0)
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    i32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.int32))
    coef = [f32(np.asarray(getattr(weights, n), np.float64).reshape(-1) / scale)
            for n in ("coef_c2", "coef_s2", "coef_cs")]
    return {"nc": nc, "ne": ne, "maxe": maxe, "edges_on_cell": i32(eoc.reshape(-1)), "n_edges_on_cell": i32(nec),
            "coef": coef, "angle": angle, "lat": lat, "length": float(mesh.nominal_min_dc) * scale}


def _launch(cp, geo, normal, tangential):
    """(launch total, the kernel's arguments) as woof.hex.cuda_horizontal_v841 forms them for the forecast."""
    nlev = int(normal.shape[0])
    length = np.float32(geo["length"])
    cs = np.float32(SMAGORINSKY_COEF)
    strain_scale = np.float32((cs * length) * (cs * length))
    ceiling = np.float32((np.float32(0.01) * (length * length)) * np.float32(np.float32(1.0) / np.float32(DT)))
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    n = np.int32
    args = (f32(normal), f32(tangential), geo["edges_on_cell"], geo["n_edges_on_cell"], *geo["coef"], strain_scale,
            ceiling, n(nlev), n(geo["nc"]), n(geo["ne"]), n(geo["maxe"]), cp.zeros((nlev, geo["nc"]), cp.float32))
    return nlev * geo["nc"], args


def _meta(cp, total, args) -> dict:
    specs = []
    for a in args:
        if isinstance(a, cp.ndarray):
            specs.append({"kind": "ndarray", "shape": list(a.shape), "dtype": str(a.dtype)})
        elif isinstance(a, (np.floating, float)):
            specs.append({"kind": "scalar", "dtype": type(a).__name__, "value": float(a)})
        else:
            specs.append({"kind": "scalar", "dtype": type(a).__name__, "value": int(a)})
    return {"grid": [(int(total) + 127) // 128], "block": [128], "shared_mem": 0, "arg_specs": specs}


def _judge(cp, geo, normal, tangential, seed) -> dict:
    """The rule's forward in binary64 at the point and a step either way along one direction, and the sides of the
    ceiling its words are on: held (on it at all three), free (under it at all three), crossing (the rest)."""
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    entry = K.load_registry()[KERNEL]
    assert list(entry.active_out_indices) == [OUT]
    total, args = _launch(cp, geo, normal, tangential)
    inputs = {i: a for i, a in enumerate(args) if isinstance(a, cp.ndarray)}
    meta = _meta(cp, total, args)
    rng = np.random.default_rng(seed)
    d = {}
    for i in STATE:
        x = cp.asnumpy(inputs[i]).astype(np.float64)
        d[i] = np.ascontiguousarray(0.01 * float(np.std(x)) * rng.standard_normal(x.shape))
    w = np.ascontiguousarray(rng.standard_normal(inputs[OUT].shape))

    def forward(move, lifted=False):
        inp = dict(inputs)
        for i, v in d.items():
            inp[i] = inputs[i].astype(cp.float64) + move * cp.asarray(v)
        m = meta
        if lifted:   # the same strain with no ceiling, to tell how far a word is from it
            m = copy.deepcopy(meta)
            m["arg_specs"][CEILING]["value"] = 3.0e38
        return cp.asnumpy(entry.fwd(inp, m, precision="f64")[OUT])

    base, plus, minus = forward(0.0), forward(+STEP), forward(-STEP)
    ceiling = float(meta["arg_specs"][CEILING]["value"])
    held = (base == ceiling) & (plus == ceiling) & (minus == ceiling)
    free = (base < ceiling) & (plus < ceiling) & (minus < ceiling)
    return {"cp": cp, "entry": entry, "args": args, "inputs": inputs, "meta": meta, "d": d, "w": w, "base": base,
            "plus": plus, "minus": minus, "centred": (forward(+FINE) - forward(-FINE)) / (2.0 * FINE),
            "raw": forward(0.0, lifted=True), "ceiling": ceiling, "held": held, "free": free,
            "crossing": ~(held | free), "rest": base == 0.0}


def _tangent(j, precision="f64"):
    cp = j["cp"]
    return cp.asnumpy(j["entry"].jvp(dict(j["inputs"]), {i: cp.asarray(v) for i, v in j["d"].items()}, j["meta"],
                                     precision=precision)[OUT])


def _gradient(j, weights, precision="f64"):
    cp = j["cp"]
    grads = j["entry"].bwd(dict(j["inputs"]), {OUT: cp.asarray(weights)}, j["meta"], precision=precision)
    return {i: cp.asnumpy(grads[i]) for i in STATE}


def _check_tangent(j, label) -> dict:
    """The tangent in binary64 against the forward: zero on the ceiling and at rest, the centred difference under
    the ceiling, and at a word that crosses within the step the slope of one of its two sides.  The centred
    difference is taken at FINE: at STEP the words whose strain the step moves by a hundredth of itself (counted as
    near_the_root) carry the difference's own truncation, 3e-6 of the whole at 1e-3 and 1e-9 at 1e-5 as measured."""
    t = _tangent(j)
    assert np.all(np.isfinite(t)), f"{label}: the tangent is not finite"
    held, free, rest, crossing = j["held"], j["free"], j["rest"], j["crossing"]
    assert not np.any(t[held]), f"{label}: a word on the ceiling carries a tangent"
    assert not np.any(t[rest]), f"{label}: a word of zero strain carries a tangent"
    judged = free & ~rest
    fd = j["centred"]
    err = float(np.linalg.norm(t[judged] - fd[judged]) / np.linalg.norm(fd[judged]))
    assert err < 1.0e-7, f"{label}: tangent against the centred difference under the ceiling, relative {err:.3e}"
    up, down = (j["plus"] - j["base"]) / STEP, (j["base"] - j["minus"]) / STEP
    size = np.maximum(np.maximum(np.abs(up), np.abs(down)), 1.0e-300)
    off = np.minimum(np.abs(t - up), np.abs(t - down)) / size
    wrong = int(np.count_nonzero(off[crossing] > 1.0e-3))
    assert wrong == 0, f"{label}: {wrong} words that cross the ceiling within the step are on neither side's slope"
    counts = {"words": int(t.size), "held": int(held.sum()), "free": int(judged.sum()), "at_rest": int(rest.sum()),
              "crossing": int(crossing.sum()),
              "near_the_root": int(np.count_nonzero(judged & (STEP * np.abs(t) > 0.01 * j["base"]))),
              "tangent_vs_centred": err,
              "largest_over_ceiling": float(j["raw"].max() / j["ceiling"])}
    print(f"MIXSWITCH {label} binary64: " + " ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}"
                                                      for k, v in counts.items()))
    return counts


def _check_transpose(j, label, precision, bar) -> None:
    t = _tangent(j, precision)
    grads = _gradient(j, j["w"], precision)
    assert all(np.all(np.isfinite(g)) for g in grads.values()), f"{label}: the gradient is not finite ({precision})"
    left = float(np.sum(j["w"] * t.astype(np.float64)))
    right = float(sum(np.sum(grads[i].astype(np.float64) * j["d"][i]) for i in STATE))
    size = float(np.sum(np.abs(j["w"] * t.astype(np.float64))))
    assert left != 0.0 and size > 0.0
    print(f"MIXSWITCH {label} transpose {precision}: |<w, J d> - <J^T w, d>| / sum|w J d| = "
          f"{abs(left - right) / size:.3e}")
    assert abs(left - right) <= bar * size, f"{label}: <w, J d> {left!r} against <J^T w, d> {right!r} ({precision})"


@pytest.fixture(scope="module")
def rough():
    cp = _card()
    from woof.hex.ad import rows as R
    try:
        mesh = R.find_mesh(MESH)
    except R.AdRowError as error:
        pytest.skip(f"the 120 km mesh is not on this machine: {error}")
    geo = _geometry(cp, mesh["grid"])
    assert (geo["nc"], geo["ne"]) == (40962, 122880)
    rng = np.random.default_rng(20260521)
    level = np.arange(NLEV, dtype=np.float64)[:, None]
    # an eastward jet of real size and, on top of it, edge noise that grows with height (1.5 m/s a level): the
    # lowest level is at rest, the low levels are far under the ceiling and the upper ones far over it
    jet = 35.0 * np.cos(geo["lat"])[None, :] ** 2 * np.minimum(level / 5.0, 1.0)
    normal = jet * np.cos(geo["angle"])[None, :] + 1.5 * level * rng.standard_normal((NLEV, geo["ne"]))
    tangential = -jet * np.sin(geo["angle"])[None, :] + 1.5 * level * rng.standard_normal((NLEV, geo["ne"]))
    j = _judge(cp, geo, normal, tangential, seed=841)
    j["geo"] = geo
    return j


def test_under_the_ceiling_the_tangent_is_the_forward_s_slope_and_on_it_zero(rough):
    counts = _check_tangent(rough, "rough winds, 120 km")
    words = counts["words"]
    assert counts["held"] > 0.05 * words and counts["free"] > 0.05 * words, "both sides of the ceiling are to be judged"
    assert counts["at_rest"] >= rough["geo"]["nc"], "the level at rest is to be judged"
    assert counts["crossing"] <= 1.0e-3 * words


@pytest.mark.parametrize("precision, bar", [("f64", 1.0e-11), ("f32", 1.0e-4)])
def test_the_reverse_is_the_transpose_with_words_on_the_ceiling_and_at_rest(rough, precision, bar):
    _check_transpose(rough, "rough winds, 120 km", precision, bar)


def test_a_word_on_the_ceiling_hands_no_gradient_back(rough):
    on_ceiling = _gradient(rough, rough["w"] * rough["held"])
    assert all(not np.any(g) for g in on_ceiling.values()), "a word on the ceiling handed a gradient to the winds"
    under = _gradient(rough, rough["w"] * (rough["free"] & ~rough["rest"]))
    assert all(np.any(g) for g in under.values()), "the words under the ceiling handed no gradient back"
    at_rest = _gradient(rough, rough["w"] * rough["rest"])
    assert all(not np.any(g) for g in at_rest.values()), "a word of zero strain handed a gradient to the winds"


def test_the_engine_holds_the_forecast_s_capped_words_in_binary32(rough):
    """The forecast's own binary32 launch inside the engine: where the kernel wrote the ceiling the tangent is zero
    and the winds take no gradient; elsewhere both are the rule's in binary64.  Words within BAND of the ceiling,
    which the two precisions may put on different sides, are counted and not judged."""
    cp = rough["cp"]
    from woof.hex import cuda_horizontal_v841 as HV
    from woof.hex.ad.compiled import engine as E
    from woof.hex.cuda_backend.runtime import KernelCache
    kernel = KernelCache().raw_kernel(KERNEL, HV._CUDA_SOURCE, module_key="hexcore.cuda_horizontal_v841")
    entry, meta, d, ceiling = rough["entry"], rough["meta"], rough["d"], rough["ceiling"]
    args = tuple(a.copy() if isinstance(a, cp.ndarray) and a.dtype == cp.float32 else a for a in rough["args"])
    grid, block = tuple(meta["grid"]), tuple(meta["block"])
    over, under = rough["raw"] > ceiling * (1.0 + BAND), rough["raw"] < ceiling * (1.0 - BAND)
    near = ~(over | under)
    assert over.sum() > 0.05 * over.size and under.sum() > 0.05 * over.size and near.sum() <= 1.0e-3 * over.size
    w = rough["w"] * ~near
    want_t = _tangent(rough)
    want_g = _gradient(rough, w)
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        for i, v in d.items():
            eng.set_tl(args[i], cp.asarray(v, dtype=cp.float32))
        eng.tl_active = True
        eng.record_cuda_launch(kernel, KERNEL, grid, block, args, {})
        eng.tl_active = False
        assert KERNEL not in eng.unhandled_kernels, f"{KERNEL} ran with no derivative rule"
        wrote = cp.asnumpy(args[OUT])
        assert np.all(wrote[over] == np.float32(ceiling)) and np.all(wrote[under] < np.float32(ceiling))
        t = eng.tl_view(args[OUT], create=False)
        assert t is not None, "the eddy viscosity carries no tangent"
        t = cp.asnumpy(t)
        assert not np.any(t[over]), "a word the forecast capped carries a tangent in the engine"
        err_t = float(np.linalg.norm(t[under] - want_t[under]) / np.linalg.norm(want_t[under]))
        assert err_t < 1.0e-4, (f"the engine's binary32 tangent under the ceiling against the rule in binary64, "
                                f"{err_t:.3e}")
    args = tuple(a.copy() if isinstance(a, cp.ndarray) and a.dtype == cp.float32 else a for a in rough["args"])
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        for i, a in enumerate(args):
            if isinstance(a, cp.ndarray) and i not in STATE and i != OUT:
                eng.mark_static(a)
        handles = eng.protect_state({str(i): args[i] for i in STATE})
        eng.active = True
        eng.record_cuda_launch(kernel, KERNEL, grid, block, args, {})
        eng.active = False
        assert KERNEL not in eng.unhandled_kernels, f"{KERNEL} ran with no derivative rule"
        eng.add_grad(args[OUT], cp.asarray(w))
        eng.reverse_all()
        err_g = {}
        for i in STATE:
            g = eng.grad_view(handles[str(i)], create=False)
            assert g is not None, f"argument {i} got no gradient"
            err_g[i] = float(np.linalg.norm(cp.asnumpy(g) - want_g[i]) / np.linalg.norm(want_g[i]))
            assert err_g[i] < 1.0e-3, (f"argument {i}: the engine's binary32 reverse against the rule in binary64, "
                                       f"{err_g[i]:.3e}")
    print(f"MIXSWITCH rough winds, 120 km engine binary32: capped={int(over.sum())} under={int(under.sum())} "
          f"near_the_ceiling_not_judged={int(near.sum())} tangent_vs_rule={err_t:.3e} "
          f"gradient_vs_rule={max(err_g.values()):.3e}")


def test_on_a_real_start_the_rule_is_the_forward_s_slope_and_its_switch_words_are_counted():
    """The same judge on a start file's own winds (its mesh, its deformation weights): how many words of a real
    state sit on the ceiling or at rest, and the tangent and transpose there."""
    path = os.environ.get(START_ENV, "").strip()
    if not path or not Path(path).is_file():
        pytest.skip(f"needs {START_ENV} (a start file with the edge-normal wind u on its own mesh)")
    cp = _card()
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        if "u" not in ds.variables or "weightsOnEdge" not in ds.variables:
            pytest.skip(f"{START_ENV} holds no edge-normal wind u with its mesh")
        normal = np.asarray(ds.variables["u"][0], np.float64).T          # (levels, edges)
        eoe = np.asarray(ds.variables["edgesOnEdge"][:], np.int64) - 1
        nee = np.asarray(ds.variables["nEdgesOnEdge"][:], np.int64)
        woe = np.asarray(ds.variables["weightsOnEdge"][:], np.float64)
    tangential = np.zeros_like(normal)                                   # the mesh's own reconstruction
    for slot in range(eoe.shape[1]):
        use = slot < nee
        tangential[:, use] += woe[use, slot][None, :] * normal[:, eoe[use, slot]]
    geo = _geometry(cp, path)
    j = _judge(cp, geo, normal, tangential, seed=842)
    label = f"start {Path(path).name}"
    _check_tangent(j, label)
    _check_transpose(j, label, "f64", 1.0e-11)
    _check_transpose(j, label, "f32", 1.0e-4)
