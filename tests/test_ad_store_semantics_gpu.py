"""Store semantics of woof.ad's derivative kernels, on a card.

Breakage this prevents (each was a silent wrong derivative):

* An in-out word read after the thread wrote it returned the kernel's INPUT
  word, so the derivative kernel computed a different function from the
  released one (woof-nam ``phys_rrtm_grrad_gases``: ``qlyr[lyb] = qlyr[lya]``
  after writing ``qlyr[lya]``; 224 primal words differed from the wheel's
  kernel).
* A word stored more than once in a thread passed its output adjoint to every
  stored value, not only the last (woof-nam ``phys_rrtm_getozn`` with pressure
  levels that are not monotone: dot test off by 0.98).
* The launcher gave in-out words the kernel does not write a tangent of 0 and a
  gradient of 0, where the derivative is 1 (``add_diff2`` launched over half its
  grid: 1,536 of 2,048 words wrong in both directions).

The first group runs a kernel written against the header views here, so it
needs only the header and a card.  The released woof-nam kernels run when
the woof-nam package (``namgpu``) is installed and the generator is built (``WOOF_AD_GEN`` names
a built cuda-ad-gen, or cargo builds it).
"""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]

_TL = r'''
#include "ad_dual_rev.cuh"
#ifndef AD_REAL
#define AD_REAL float
#endif
using ad_scalar_t = AD_REAL;
extern "C" __global__ void rw_tl(
    const ad_scalar_t* __restrict__ _ad_v_x, const ad_scalar_t* __restrict__ _ad_d_x,
    const ad_scalar_t* _ad_vin_q, const ad_scalar_t* _ad_din_q,
    ad_scalar_t* _ad_vout_q, ad_scalar_t* _ad_dout_q,
    ad_scalar_t* __restrict__ _ad_v_y, ad_scalar_t* __restrict__ _ad_d_y,
    ad_scalar_t* __restrict__ _ad_v_z, ad_scalar_t* __restrict__ _ad_d_z, int n)
{
    using namespace ad;
    using ad_t = Dual<ad_scalar_t>;
    DualInPtr<ad_scalar_t> x{_ad_v_x, _ad_d_x};
    DualInOutPtr<ad_scalar_t> q{_ad_vin_q, _ad_din_q, _ad_vout_q, _ad_dout_q};
    DualOutPtr<ad_scalar_t> y{_ad_v_y, _ad_d_y};
    DualOutPtr<ad_scalar_t> z{_ad_v_z, _ad_d_z};
#include "rw_body.inc"
}
'''

_AD = r'''
#include "ad_dual_rev.cuh"
#ifndef AD_REAL
#define AD_REAL float
#endif
using ad_scalar_t = AD_REAL;
extern "C" __global__ void rw_ad(
    const ad_scalar_t* __restrict__ _ad_v_x, ad_scalar_t* __restrict__ _ad_g_x,
    const ad_scalar_t* _ad_vin_q, ad_scalar_t* _ad_vout_q,
    const ad_scalar_t* _ad_gy_q, ad_scalar_t* _ad_gx_q,
    ad_scalar_t* __restrict__ _ad_v_y, const ad_scalar_t* __restrict__ _ad_gy_y,
    ad_scalar_t* __restrict__ _ad_v_z, const ad_scalar_t* __restrict__ _ad_gy_z, int n,
    ad::RevNode<ad_scalar_t>* _ad_tape_nodes, ad_scalar_t* _ad_tape_adj, size_t _ad_tape_max_threads,
    uint32_t _ad_tape_max_nodes, int* _ad_tape_overflow, int _ad_use_atomic,
    uint32_t* _ad_thread_n_nodes, uint32_t* _ad_peak_nodes)
{
    using namespace ad;
    using ad_t = RevVar<ad_scalar_t>;
    RevTape<ad_scalar_t> _ad_tape(_ad_tape_nodes, _ad_tape_adj, ad_flat_tid(), _ad_tape_max_threads,
                                  _ad_tape_max_nodes, _ad_tape_overflow, _ad_thread_n_nodes, _ad_peak_nodes);
    ad_scalar_t* _ad_grad_inputs[2] = { _ad_g_x, _ad_gx_q };
    RevSweepGuard<ad_scalar_t> _ad_guard{&_ad_tape, _ad_grad_inputs, _ad_use_atomic == 1, _ad_use_atomic == 2};
    RevInPtr<ad_scalar_t> x{_ad_v_x, &_ad_tape, 0u, 0};
    RevInOutPtr<ad_scalar_t> q{_ad_vin_q, _ad_vout_q, _ad_gy_q, &_ad_tape, 1u, 0};
    RevOutPtr<ad_scalar_t> y{_ad_v_y, _ad_gy_y, &_ad_tape};
    RevOutPtr<ad_scalar_t> z{_ad_v_z, _ad_gy_z, &_ad_tape};
#include "rw_body.inc"
}
'''

# The kernel body, as the generator emits one: original code over the views.
# q has 4n words; the kernel writes [0, 2n) and [3n, 4n) and leaves [2n, 3n) alone.
_BODY = r'''
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ad_t xi = x[i];
    q[2 * i] = xi * xi;                       // store ...
    q[2 * i + 1] = q[2 * i] * 3.0f;           // ... and read it back (grrad_gases qlyr)
    q[2 * i] += xi;                           // read-modify-store of the same word
    q[3 * n + i] = q[2 * i];                  // word to word on one array (grrad_gases lextop)
    y[i] = xi * 2.0f;                         // a word stored twice (getozn o3mmr):
    y[i] = xi * 5.0f;                         //   only this value survives
    z[i] = xi;                                // an active value overwritten by a constant:
    z[i] = 1.0f;                              //   derivative zero
'''

_META = {"source": "test", "scalar_type": "float", "kernels": [{
    "name": "rw", "tl_name": "rw_tl", "ad_name": "rw_ad", "args": [
        {"name": "x", "type": "float", "role": "in", "array_id": 0},
        {"name": "q", "type": "float", "role": "inout", "array_id": 1},
        {"name": "y", "type": "float", "role": "out"},
        {"name": "z", "type": "float", "role": "out"},
        {"name": "n", "type": "int", "role": "passive_scalar"}]}]}


def _store_kernels(tmp_path, precision):
    from woof.ad.kernels import DerivativeKernels
    (tmp_path / "rw_tl.cu").write_text(_TL, encoding="utf-8")
    (tmp_path / "rw_ad.cu").write_text(_AD, encoding="utf-8")
    (tmp_path / "rw_body.inc").write_text(_BODY, encoding="utf-8")
    (tmp_path / "rw_ad_meta.json").write_text(json.dumps(_META), encoding="utf-8")
    return DerivativeKernels("rw", options=("-std=c++17", f"-I{tmp_path}"), precision=precision,
                             generated_dir=tmp_path, route="rawmodule")


@requires_gpu
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_read_after_write_last_store_and_untouched_words(tmp_path, precision):
    import cupy as cp
    dk = _store_kernels(tmp_path, precision)
    n = 300
    rng = np.random.default_rng(7)
    x = 0.5 + rng.random(n)
    q = 0.5 + rng.random(4 * n)
    dx, dq = rng.standard_normal(n), rng.standard_normal(4 * n)
    wq, wy, wz = rng.standard_normal(4 * n), rng.standard_normal(n), rng.standard_normal(n)
    dt = np.dtype(precision)
    x, q, dx, dq, wq, wy, wz = (a.astype(dt).astype(np.float64) for a in (x, q, dx, dq, wq, wy, wz))
    values = {"x": cp.asarray(x), "q": cp.asarray(q), "y": cp.zeros(n), "z": cp.zeros(n)}
    grid, block = ((n + 127) // 128, 1, 1), (128, 1, 1)
    tol = 1e-5 if precision == "float32" else 1e-12

    # Forward and tangent by hand.
    q_ref, dq_ref = q.copy(), dq.copy()
    q_ref[0:2 * n:2], dq_ref[0:2 * n:2] = x * x + x, (2 * x + 1) * dx
    q_ref[1:2 * n:2], dq_ref[1:2 * n:2] = 3 * x * x, 6 * x * dx
    q_ref[3 * n:], dq_ref[3 * n:] = x * x + x, (2 * x + 1) * dx
    outs, douts = dk.tangent("rw", grid, block, values, {"x": cp.asarray(dx), "q": cp.asarray(dq)}, {"n": n})
    np.testing.assert_allclose(cp.asnumpy(outs["q"]), q_ref, rtol=tol)       # read after write
    np.testing.assert_allclose(cp.asnumpy(douts["q"]), dq_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(cp.asnumpy(outs["y"]), 5 * x, rtol=tol)
    np.testing.assert_allclose(cp.asnumpy(douts["y"]), 5 * dx, rtol=tol, atol=tol)
    assert not cp.asnumpy(douts["z"]).any()

    # Adjoint by hand: only the last store of y and z seeds; untouched q words pass through.
    seeds = {"q": cp.asarray(wq), "y": cp.asarray(wy), "z": cp.asarray(wz)}
    for scatter in ("deterministic", "atomic"):
        outs_a, g, _ = dk.adjoint("rw", grid, block, values, seeds, {"n": n}, scatter=scatter, max_nodes=64)
        np.testing.assert_allclose(cp.asnumpy(outs_a["q"]), q_ref, rtol=tol)
        gx_ref = (2 * x + 1) * (wq[0:2 * n:2] + wq[3 * n:]) + 6 * x * wq[1:2 * n:2] + 5 * wy
        gq_ref = np.concatenate([np.zeros(2 * n), wq[2 * n:3 * n], np.zeros(n)])
        np.testing.assert_allclose(cp.asnumpy(g["x"]), gx_ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(cp.asnumpy(g["q"]), gq_ref, rtol=tol, atol=tol)


@requires_gpu
def test_store_log_counts_against_the_tape_and_overflows_by_name(tmp_path):
    from woof.ad.tape import TapeOverflow
    import cupy as cp
    dk = _store_kernels(tmp_path, "float32")
    n = 64
    values = {"x": cp.ones(n), "q": cp.ones(4 * n), "y": cp.zeros(n), "z": cp.zeros(n)}
    seeds = {"q": cp.ones(4 * n), "y": cp.ones(n), "z": cp.ones(n)}
    with pytest.raises(TapeOverflow, match="output word"):
        dk.adjoint("rw", (1, 1, 1), (64, 1, 1), values, seeds, {"n": n}, max_nodes=8)


@requires_gpu
def test_add_diff2_words_it_does_not_write_keep_tangent_and_seed():
    """The shipped add_diff2 kernels launched over the first half of x only."""
    import cupy as cp
    from woof.ad.kernels import DerivativeKernels, forward_options
    nlev, ny, nx = 4, 8, 64
    rng = np.random.default_rng(3)
    f = (0.5 + rng.random((nlev, ny, nx))).astype(np.float32)
    tend = rng.standard_normal((nlev, ny, nx)).astype(np.float32)
    values = {"f": cp.asarray(f), "tend": cp.asarray(tend),
              "rdzf": cp.full(nlev, 1e-3, np.float32), "rdzc": cp.full(nlev, 1e-3, np.float32)}
    scalars = {"kh": 2.0e4, "kv": 50.0, "dx_inv2": 1.0 / 12000.0 ** 2, "dy_inv2": 1.0 / 12000.0 ** 2,
               "nlev": nlev, "ny": ny, "nys": ny, "nx": nx, "nxs": nx, "wstag": 0}
    grid, block = (1, ny, nlev), (nx // 2, 1, 1)
    dk = DerivativeKernels("diffusion", options=forward_options("diffusion"), precision="float32")
    dtend = rng.standard_normal((nlev, ny, nx)).astype(np.float32)
    df = rng.standard_normal((nlev, ny, nx)).astype(np.float32)
    outs, d = dk.tangent("add_diff2", grid, block, values, {"f": cp.asarray(df), "tend": cp.asarray(dtend)},
                         scalars)
    untouched = np.zeros((nlev, ny, nx), bool)
    untouched[:, :, nx // 2:] = True
    np.testing.assert_array_equal(cp.asnumpy(outs["tend"])[untouched], tend[untouched])
    np.testing.assert_array_equal(cp.asnumpy(d["tend"])[untouched], dtend[untouched])
    w = rng.standard_normal((nlev, ny, nx)).astype(np.float32)
    outs_a, g, _ = dk.adjoint("add_diff2", grid, block, values, {"tend": cp.asarray(w)}, scalars,
                              scatter="deterministic", max_nodes=64)
    np.testing.assert_array_equal(cp.asnumpy(outs_a["tend"])[untouched], tend[untouched])
    # tend += lap: d tend_out / d tend_in is 1 at every word, written or not.
    np.testing.assert_allclose(cp.asnumpy(g["tend"]), w, rtol=1e-6)


_WRITES_INPUT = r'''
#include "ad_dual_rev.cuh"
using ad_scalar_t = AD_REAL;
extern "C" __global__ void w_k(const ad_scalar_t* v, const ad_scalar_t* d, int n) {
    ad::%s<ad_scalar_t> x{%s};
    int i = threadIdx.x;
    if (i < n) x[i] = x[i] * 2.0f;   // an output taken for an input (sas.cu's ws, setalb's sfcalb)
}
'''


@requires_gpu
@pytest.mark.parametrize("view,init", [("DualInPtr", "v, d"), ("RevInPtr", "v, nullptr, 0u, 0")])
def test_a_store_into_an_input_view_does_not_compile(view, init):
    """sas_ksas_column and phys_rrtm_setalb: stores into arrays the generator had
    taken for inputs compiled into stores to discarded temporaries, so the
    derivative kernel's forward differed from the released kernel (864 words) or
    never wrote its output (64 words).  Input views now return const values."""
    import cupy as cp
    from woof.ad.kernels import HEADER_DIR
    src = _WRITES_INPUT % (view, init)
    with pytest.raises(Exception, match="no operator|operator=|const"):
        cp.RawModule(code=src, options=("-std=c++17", f"-I{HEADER_DIR}", "-DAD_REAL=float")).compile()


# ------------------------------------------------------------------ released woof-nam kernels
def _generator():
    exe = os.environ.get("WOOF_AD_GEN")
    if exe and Path(exe).exists():
        return Path(exe)
    cargo = shutil.which("cargo")
    if cargo is None:
        return None
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target-ad-gen"))
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet", "--manifest-path",
                    str(ROOT / "tools" / "ad" / "cuda-ad-gen" / "Cargo.toml")], check=True,
                   env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    return target / "release" / "cuda-ad-gen"


def _woof_kernel(tmp_path, kernel):
    # the woof-nam package installs its code as the top-level package `namgpu`
    spec = importlib.util.find_spec("namgpu")
    gen = _generator()
    if spec is None or gen is None:
        pytest.skip("needs the woof-nam package and a built cuda-ad-gen")
    src = Path(spec.submodule_search_locations[0]) / "kernels" / f"{kernel}.cu"
    subprocess.run([str(gen), "--input", str(src), "--out-dir", str(tmp_path), "--stem", kernel,
                    "--source-label", f"namgpu/kernels/{kernel}.cu"],
                   check=True, capture_output=True)
    # the kernels include their shared header (nmmb_common.cuh) from their own folder
    return src.read_text(encoding="utf-8"), ("-std=c++17", f"-I{src.parent}")


@requires_gpu
def test_woof_nam_grrad_gases_primal_is_the_released_kernel(tmp_path):
    """qlyr and tvly are written, then read back for the extra top layer."""
    import cupy as cp
    from woof.ad.kernels import DerivativeKernels
    fwd, opts = _woof_kernel(tmp_path, "phys_rrtm_grrad_gases")
    im, jm, lm = 8, 8, 6
    lmk, lmp = lm + 1, lm + 2
    rng = np.random.default_rng(11)
    shape3 = lambda nl: (nl, jm, im)  # noqa: E731
    values = {
        "plyr": 0.5 + rng.random(shape3(lmk)), "plvl": 0.5 + rng.random(shape3(lmp)),
        "tlyr": 250 + 30 * rng.random(shape3(lmk)), "tskn": 280 + 10 * rng.random((jm, im)),
        "tgrs": 250 + 30 * rng.random(shape3(lm)), "qgrs": 1e-3 * (0.5 + rng.random(shape3(lm))),
        "tlvl": np.zeros(shape3(lmp)), "tvly": np.zeros(shape3(lmk)), "qlyr": np.zeros(shape3(lmk)),
        "tem2da": np.zeros(shape3(lmk)), "tem2db": np.zeros(shape3(lmp)), "tsfa": np.zeros((jm, im))}
    values = {k: cp.asarray(v.astype(np.float32)) for k, v in values.items()}
    scalars = {"im": im, "jm": jm, "lm": lm, "ivflip": 0}
    grid, block = (1, 1, 1), (im * jm, 1, 1)
    dk = DerivativeKernels("phys_rrtm_grrad_gases", options=opts, precision="float32",
                           generated_dir=tmp_path, route="rawmodule")
    outs, _ = dk.tangent("phys_rrtm_grrad_gases", grid, block, values, {}, scalars)
    eng = cp.RawModule(code=fwd, options=opts).get_function("phys_rrtm_grrad_gases")
    bufs = {k: v.copy() for k, v in values.items()}
    args = [bufs[a["name"]] if a["role"] != "passive_scalar" else np.int32(scalars[a["name"]])
            for a in dk.args("phys_rrtm_grrad_gases")]
    eng(grid, block, tuple(args))
    for name in outs:
        a, b = cp.asnumpy(bufs[name]), cp.asnumpy(outs[name])
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=0, err_msg=name)


@requires_gpu
def test_woof_nam_getozn_adjoint_is_the_transpose_with_repeated_stores(tmp_path):
    """Pressure brackets that are not monotone store o3mmr several times per word."""
    import cupy as cp
    from woof.ad import gates
    from woof.ad.kernels import DerivativeKernels
    _, opts = _woof_kernel(tmp_path, "phys_rrtm_getozn")
    im, jm, nlev, jmr, loz = 8, 8, 6, 4, 7
    rng = np.random.default_rng(5)
    values = {"prslk": 0.5 + rng.random((nlev, jm, im)), "xlat": 0.6 + 0.6 * rng.random((jm, im)),
              "o3r": 0.5 + rng.random((12, loz, jmr)), "pkstr": 0.5 + rng.random(loz),
              "o3mmr": np.zeros((nlev, jm, im))}
    values = {k: cp.asarray(v.astype(np.float32).astype(np.float64)) for k, v in values.items()}
    scalars = {"im": im, "jm": jm, "nlev": nlev, "jmr": jmr, "loz": loz, "k1oz": 1, "k2oz": 2,
               "facoz": 0.4, "blte": 20.0, "dlte": 20.0, "ivflip": 0}
    grid, block = (1, 1, 1), (im * jm, 1, 1)
    dk = DerivativeKernels("phys_rrtm_getozn", options=opts, precision="float64",
                           generated_dir=tmp_path, route="rawmodule")
    dx = {k: cp.asarray(rng.standard_normal(values[k].shape)) for k in dk.active_inputs("phys_rrtm_getozn")}
    w = {"o3mmr": cp.asarray(rng.standard_normal((nlev, jm, im)))}
    _, d = dk.tangent("phys_rrtm_getozn", grid, block, values, dx, scalars)
    _, g, _ = dk.adjoint("phys_rrtm_getozn", grid, block, values, w, scalars, max_nodes=4096)
    lhs = float(sum(float(cp.sum(d[k] * w[k])) for k in w))
    rhs = float(sum(float(cp.sum(dx[k] * g[k])) for k in dx))
    assert gates.dot_test(lhs, rhs, "float64")["holds"], (lhs, rhs)


@requires_gpu
def test_float32_kernels_refuse_to_round_an_active_double_array(tmp_path):
    """physics_params.cu: double inputs, float output.  The generator makes the double
    arrays active at AD_REAL; in float32 the launcher would round them to float, and the
    derivative would belong to a different function.  float64 runs them exactly."""
    import cupy  # noqa: F401  (device-bound)
    from woof.ad.kernels import DerivativeKernels, RefusedKernel
    meta = {"source": "t", "scalar_type": "float", "kernels": [{"name": "s", "tl_name": "s_tl", "ad_name": "s_ad",
            "args": [{"name": "v", "type": "double", "role": "in", "array_id": 0},
                     {"name": "o", "type": "float", "role": "out"}]}]}
    (tmp_path / "s_ad_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    dk = DerivativeKernels("s", options=("-std=c++17",), precision="float32", generated_dir=tmp_path)
    with pytest.raises(RefusedKernel, match="rounded to float"):
        dk.tangent("s", (1, 1, 1), (1, 1, 1), {}, {}, {})
    with pytest.raises(RefusedKernel, match="rounded to float"):
        dk.adjoint("s", (1, 1, 1), (1, 1, 1), {}, {}, {})
