# SPDX-License-Identifier: Apache-2.0
"""``external_tendency_f32`` has a generated derivative rule in the compiled engine (woof.hex.ad.compiled).

The coupled gfs_v17 step launches ``external_tendency_f32`` once a step for each of the thirteen fields the physics
returns: the physics' tendencies reach the dynamics through it, so the window's tangent carries the physics' tangent
into the dynamics through this rule, and the reverse hands the dynamics' gradient back to the physics through it.

THE BREAKAGE THIS PREVENTS: the rule was a forward, a tangent and a reverse written by hand in Python beside the
kernel (mpas_dycore_ad._make_external_tendency_entry), tied to nothing in the kernel's text.  It is now generated from
the kernel's own text (tools/ad/gen_external_tendency_rule.py).  The kernel's text has no branch on the tendency it
adds (``tend - (0 - ext)``, the same words as the earlier ``if (ext != 0) tend += ext``): a rule generated from the
branched text would carry no tangent through a zero word of ext and pass no gradient to tend there, while a
physics tendency is exactly zero over much of the globe (no ice above a warm column, no boundary-layer rate aloft).

The unit check runs on the real 120 km mesh's shape (x1.40962: 55 levels over its 40,962 cells) with tendencies of
real size that are exactly zero over a part of the globe: the kernel's words against the earlier form's, the
tangent against a centred difference of the forward and the transpose in binary64 and binary32, then the rule
inside the engine against the forecast's own launch (tangent, reverse with the tape on the card, reverse with host
offload).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

NAME = "external_tendency_f32"
STEM = "mpas_external_tendency"
ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / ".." / ".." / "woof" / "hex" / "ad" / "compiled" / "kernels" / "generated"
TOOL = ROOT / "tools" / "ad" / "gen_external_tendency_rule.py"
MESH = "x1.40962"
NLEV = 55
N, EXT, TEND = 0, 1, 2
THREADS = 128

#: the kernel's earlier text, whose words the forecast wrote before the rule was generated
EARLIER = r'''
extern "C" __global__ void external_tendency_f32(const int n, const float *ext, float *tend)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const float x = ext[i];
    if (x != 0.0f) tend[i] = tend[i] + x;
}
'''


def _tool():
    spec = importlib.util.spec_from_file_location("gen_external_tendency_rule", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ no card needed
def test_the_kernel_has_a_generated_rule_in_the_manifest():
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    assert NAME in manifest, f"{NAME} has no generated derivative rule"
    row = manifest[NAME]
    assert row["stem"] == STEM
    roles = [(a["name"], a["role"]) for a in row["meta"]["args"]]
    assert roles == [("n", "passive_scalar"), ("ext", "in"), ("tend", "inout")]
    for kind in ("tl", "ad"):
        text = (GENERATED / f"{STEM}_{kind}.cu").read_text(encoding="utf-8")
        assert f"void {NAME}_{kind}(" in text
        assert '#include "mpas_ad_helpers.cuh"' in text


def test_the_rule_is_of_the_forward_kernel_as_it_stands():
    """The generated files name the sha256 of the text they were made from; the kernel's text today has it.
    A change to the forward kernel with no regeneration fails here."""
    if not TOOL.exists():
        pytest.skip("the regeneration tool is not in this tree (an installed package)")
    from woof.hex.ad import external_tendency as ET
    tool = _tool()
    assert tool.generator_input() in ET.SOURCE, "the generator reads the kernel the forecast compiles"
    want = hashlib.sha256(tool.generator_input().encode("utf-8")).hexdigest()
    for kind in ("tl", "ad"):
        head = (GENERATED / f"{STEM}_{kind}.cu").read_text(encoding="utf-8").splitlines()[:4]
        assert any(want in line for line in head), f"{STEM}_{kind}.cu was not generated from today's {NAME}"


def test_the_registry_offers_the_generated_rule_and_no_rule_written_by_hand():
    pytest.importorskip("cupy")
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    assert not hasattr(K, "_make_external_tendency_entry"), "the hand-written rule is back"
    entry = K.load_registry()[NAME]
    assert entry.fwd.__qualname__.startswith("_make_generated_entry."), "the registry's rule is not the generated one"
    assert entry.family == "mpas_couple" and not entry.is_special
    assert (entry.active_in_indices, entry.active_out_indices, entry.inout_indices) == ([EXT, TEND], [TEND], [TEND])
    # every thread reads and writes its own word: the reverse writes its gradients directly
    assert not entry.use_deterministic_scatter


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
    import netCDF4
    with netCDF4.Dataset(str(grid)) as ds:
        lat = np.asarray(ds.variables["latCell"][:], np.float64)
        lon = np.asarray(ds.variables["lonCell"][:], np.float64)
    ncells = int(lat.size)
    assert ncells == 40962
    rng = np.random.default_rng(20260521)
    k = np.arange(NLEV)[:, None]
    # a potential-temperature tendency of real size (K/s): heating in the lowest 20 levels of the tropics and the
    # storm tracks, nothing above level 30 and nothing over a third of the columns: zero words where the physics
    # returns none, as the ice and boundary-layer rates are
    ext = 2.0e-4 * np.exp(-k / 12.0) * (np.cos(lat) ** 2 + 0.5 * np.sin(3 * lon) * np.cos(2 * lat))[None, :]
    ext = ext * (1.0 + 0.1 * rng.standard_normal((NLEV, ncells)))
    ext[30:, :] = 0.0
    ext[:, rng.random(ncells) < 0.33] = 0.0
    # the rate it joins: another scheme's tendency of the same size, with zero words of both signs
    tend = 1.0e-4 * rng.standard_normal((NLEV, ncells))
    tend[40:, ::3] = 0.0
    tend[40:, 1::3] = -0.0
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    zeros = ext == 0.0
    assert 0.3 < zeros.mean() < 0.7
    d = {EXT: rng.standard_normal((NLEV, ncells)) * 1.0e-4, TEND: rng.standard_normal((NLEV, ncells)) * 1.0e-4}
    w = {TEND: rng.standard_normal((NLEV, ncells))}
    return {"cp": cp, "ext": f32(ext), "tend": f32(tend), "zeros": zeros, "d": d, "w": w, "size": NLEV * ncells}


def _meta(cp, args, size):
    specs = []
    for a in args:
        if isinstance(a, cp.ndarray):
            specs.append({"kind": "ndarray", "shape": list(a.shape), "dtype": str(a.dtype)})
        else:
            specs.append({"kind": "scalar", "dtype": type(a).__name__, "value": int(a)})
    return {"grid": [(size + THREADS - 1) // THREADS], "block": [THREADS], "shared_mem": 0, "arg_specs": specs}


def _inputs(case, n=None, shift=None, h=0.0):
    """The rule's inputs {argument: card array} with the active ones moved by ``h * shift`` (binary64)."""
    cp = case["cp"]
    args = (np.int32(case["size"] if n is None else n), cp.asarray(case["ext"]), cp.asarray(case["tend"]))
    inputs = {i: a for i, a in enumerate(args) if isinstance(a, cp.ndarray)}
    if shift is not None:
        for i, dv in shift.items():
            inputs[i] = inputs[i].astype(cp.float64) + h * cp.asarray(dv)
    return inputs, _meta(cp, args, case["size"])


def _kernel(source):
    """The kernel as the forecast's kernel cache builds it (CuPy's RawModule route, which adds -ftz=true: subnormal
    operands and results are flushed to zero of their sign)."""
    from woof.hex.ad import external_tendency as ET
    from woof.hex.cuda_backend.runtime import KernelCache
    return KernelCache().raw_kernel(NAME, source, module_key=ET.MODULE_KEY)


def _subnormal(a):
    return (a != 0.0) & (np.abs(a) < np.finfo(np.float32).tiny)


def test_the_forward_writes_the_words_of_the_earlier_form(case):
    """The branch-free kernel writes what the earlier form wrote, word for word, on the real-size tendencies and on
    every binary32 class (zeros of both signs, subnormals, infinities, NaNs, random words) for both operands, as the
    forecast builds it, except where the earlier form skipped the add (ext zero or subnormal: the build flushes) over
    a tend word that is a NaN (now the card's canonical NaN) or subnormal (now the zero of its sign, the value every
    flushing operation reads it as)."""
    cp = case["cp"]
    from woof.hex.ad import external_tendency as ET
    rng = np.random.default_rng(7)
    special = np.array([0.0, -0.0, 1.0e-45, -1.0e-45, 1.0e-39, -1.0e-39, np.inf, -np.inf, np.nan, 1.0, -1.0,
                        3.4e38, -3.4e38, 1.0e-4, -1.0e-4], dtype=np.float32)
    a, b = np.meshgrid(special, special, indexing="ij")
    words = rng.integers(0, 2 ** 32, size=2_000_000, dtype=np.uint64).astype(np.uint32).view(np.float32)
    pairs = [(case["ext"].reshape(-1), case["tend"].reshape(-1)),
             (a.reshape(-1), b.reshape(-1)),
             (words[:1_000_000], words[1_000_000:]),
             (np.zeros(4096, np.float32), words[:4096])]
    # the gfs_v17 window adds into zeroed tendencies: there every word is the earlier form's, whatever ext holds
    window = [(case["ext"].reshape(-1), np.zeros(case["size"], np.float32)),
              (words[:1_000_000], np.zeros(1_000_000, np.float32))]
    for ext, tend in pairs + window:
        n = ext.size
        outs = []
        for source in (EARLIER, ET.SOURCE):
            t = cp.asarray(tend)
            _kernel(source)(((n + THREADS - 1) // THREADS,), (THREADS,), (np.int32(n), cp.asarray(ext), t))
            outs.append(cp.asnumpy(t).view(np.uint32))
        new = outs[1].view(np.float32)
        differ = outs[0] != outs[1]
        skipped = (ext == 0.0) | _subnormal(ext)
        nan_kept = skipped & np.isnan(tend)
        flushed = skipped & _subnormal(tend)
        left = differ & ~(nan_kept | flushed)
        assert not np.any(left), f"{int(np.sum(left))} words differ from the earlier form"
        assert np.all(np.isnan(new[nan_kept]))
        assert np.all((new[flushed] == 0.0) & (np.signbit(new[flushed]) == np.signbit(tend[flushed])))
        assert np.any(skipped) and not np.any(differ & ~skipped)
        if not np.any(tend):
            assert not np.any(differ), "a word of the window's add differs from the earlier form"


def test_the_tangent_is_the_centred_difference_of_the_forward_on_the_real_mesh(case):
    cp = case["cp"]
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    entry = K.load_registry()[NAME]
    inputs, meta = _inputs(case)
    tl = cp.asnumpy(entry.jvp(inputs, {i: cp.asarray(v) for i, v in case["d"].items()}, meta, precision="f64")[TEND])
    h = 1.0e-3
    plus = entry.fwd(_inputs(case, shift=case["d"], h=+h)[0], meta, precision="f64")[TEND]
    minus = entry.fwd(_inputs(case, shift=case["d"], h=-h)[0], meta, precision="f64")[TEND]
    fd = cp.asnumpy((plus - minus) / (2.0 * h))
    err = np.linalg.norm(tl - fd) / np.linalg.norm(fd)
    assert err < 1.0e-9, f"tangent against the centred difference, relative {err:.3e}"
    # the identity add at every word, the zero words of ext included (a rule of the branched text carried d tend
    # alone there)
    want = case["d"][TEND] + case["d"][EXT]
    z = case["zeros"]
    assert np.allclose(tl[z], want[z], rtol=1e-14, atol=0.0)
    assert np.allclose(tl, want, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("precision, bar", [("f64", 1.0e-12), ("f32", 2.0e-5)])
@pytest.mark.parametrize("part", [1.0, 0.6])
def test_the_reverse_is_the_transpose_of_the_tangent_on_the_real_mesh(case, precision, bar, part):
    """The whole field (n = every word, as the forecast launches it) and a launch over its first 60 per cent (the
    words past n are left as they are, forward, tangent and reverse)."""
    cp = case["cp"]
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    entry = K.load_registry()[NAME]
    n = int(case["size"] * part)
    inputs, meta = _inputs(case, n=n)
    tl = entry.jvp(inputs, {i: cp.asarray(v) for i, v in case["d"].items()}, meta, precision=precision)
    g = entry.bwd(inputs, {TEND: cp.asarray(case["w"][TEND])}, meta, precision=precision)
    left = float(np.sum(cp.asnumpy(tl[TEND]).astype(np.float64) * case["w"][TEND]))
    right = sum(float(np.sum(cp.asnumpy(g[i]).astype(np.float64) * case["d"][i])) for i in (EXT, TEND))
    assert left != 0.0
    assert abs(left - right) <= bar * abs(left), f"<w, J d> {left!r} against <J^T w, d> {right!r} ({precision})"
    gext = cp.asnumpy(g[EXT]).reshape(-1)
    assert np.all(gext[n:] == 0.0), "ext past n takes no gradient"
    assert np.allclose(cp.asnumpy(g[TEND]), case["w"][TEND], rtol=2e-7, atol=0.0), "tend passes its gradient through"


def test_the_engine_carries_the_tangent_of_the_forecast_s_own_launch(case):
    cp = case["cp"]
    from woof.hex.ad import external_tendency as ET
    from woof.hex.ad.compiled import engine as E
    kernel = _kernel(ET.SOURCE)
    ext, tend = cp.asarray(case["ext"]), cp.asarray(case["tend"])
    n = case["size"]
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        eng.set_tl(ext, cp.asarray(case["d"][EXT], dtype=cp.float32))
        eng.set_tl(tend, cp.asarray(case["d"][TEND], dtype=cp.float32))
        eng.tl_active = True
        eng.record_cuda_launch(kernel, NAME, ((n + THREADS - 1) // THREADS,), (THREADS,), (np.int32(n), ext, tend), {})
        eng.tl_active = False
        assert NAME not in eng.unhandled_kernels, f"{NAME} ran with no derivative rule"
        want = case["d"][TEND] + case["d"][EXT]
        t = eng.tl_view(tend, create=False)
        assert t is not None, "tend carries no tangent"
        err = np.linalg.norm(cp.asnumpy(t).reshape(want.shape) - want) / np.linalg.norm(want)
        assert err < 1.0e-6, f"the engine's binary32 tangent against the identity add, {err:.3e}"
    assert np.array_equal(cp.asnumpy(tend), (case["tend"] - (np.float32(0.0) - case["ext"])).astype(np.float32))


@pytest.mark.parametrize("offload", [False, True])
def test_the_engine_s_reverse_gives_ext_and_tend_their_gradient(case, offload, tmp_path):
    cp = case["cp"]
    from woof.hex.ad import external_tendency as ET
    from woof.hex.ad.compiled import engine as E
    kernel = _kernel(ET.SOURCE)
    ext, tend = cp.asarray(case["ext"]), cp.asarray(case["tend"])
    n = case["size"]
    words = (dict(use_fast_gather=True, offload_intermediates=True, offload_inputs=True, offload_dir=str(tmp_path))
             if offload else dict(use_fast_gather=False))
    with E.NativeCompiledAdjointEngine(precision="f32", **words) as eng:
        handles = eng.protect_state({"ext": ext, "tend": tend})
        eng.active = True
        eng.record_cuda_launch(kernel, NAME, ((n + THREADS - 1) // THREADS,), (THREADS,), (np.int32(n), ext, tend), {})
        eng.active = False
        assert NAME not in eng.unhandled_kernels, f"{NAME} ran with no derivative rule"
        eng.add_grad(tend, cp.asarray(case["w"][TEND]))
        eng.reverse_all()
        for key in ("ext", "tend"):
            g = eng.grad_view(handles[key], create=False)
            assert g is not None, f"{key} got no gradient"
            ref = case["w"][TEND]
            err = np.linalg.norm(cp.asnumpy(g).reshape(ref.shape) - ref) / np.linalg.norm(ref)
            assert err < 1.0e-6, f"{key}: the engine's reverse against the identity add, {err:.3e}"
