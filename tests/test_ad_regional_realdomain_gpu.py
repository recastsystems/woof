"""The regional adjoint on what a real (map-projected, real-date) domain launches, on a card.

Breakage these prevent:
- the shortwave input broadcast the engine launches on real-date runs
  (``rrtmgp_prepare_sw_inputs_fp64``: the solar zenith cosine arrives in
  float64) having no derivative, so every real-date window stopped at its first
  radiation step; its handlers must be the derivative of the released kernel
  (Taylor test against a float64 build of the same source), each other's
  transpose (dot test), repeatable, and zero for a zero input;
- a kernel with no handler running on with no derivative: the adjoint must
  stop at the launch and name the kernel and what brought it in;
- the per-kernel dot test (G2) passing a kernel whose adjoint uses the
  cotangent of an output its tangent-linear leaves out.  In a run the recorder
  gives the adjoint a cotangent for every output a launch wrote; G2 gave one
  only for the outputs the tangent-linear returned, so it could not see such a
  pair (the regional record's F1, thompson_adapter_entry, was this shape in the
  outside drop's engines); and G2 passing a kernel that has no tangent-linear
  handler at all.
"""
import re
import pathlib

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _sw_double_build():
    """rrtmgp_prepare_sw_inputs_fp64 from the released source, every float made double."""
    import cupy as cp
    src = (ROOT / "woof" / "core" / "kernels" / "rrtmgp_cloud.cu").read_text(encoding="utf-8")
    m = re.search(r'extern "C" __global__ void rrtmgp_prepare_sw_inputs_fp64\(.*?\n}\n', src, re.S)
    assert m, "rrtmgp_prepare_sw_inputs_fp64 not found in rrtmgp_cloud.cu"
    body = m.group(0).replace("__double2float_rn(", "(")
    body = re.sub(r"\bfloat\b", "double", body)
    body = body.replace("rrtmgp_prepare_sw_inputs_fp64", "sw_inputs_f64")
    return cp.RawModule(code=body).get_function("sw_inputs_f64")


def _sw_case(seed=3, ncol=611, ngpt=224, nlay=56):
    rng = np.random.default_rng(seed)
    albedo = rng.uniform(0.05, 0.9, ncol).astype(np.float32)
    solar = rng.uniform(0.0, 30.0, ngpt).astype(np.float32)
    mu = rng.uniform(0.05, 1.0, ncol).astype(np.float64)
    return albedo, solar, mu, ncol, ngpt, nlay


def _released_sw(albedo, solar, mu, ncol, ngpt, nlay):
    import cupy as cp
    from woof.core.kernels import get_kernel
    outs = (cp.zeros((ncol, ngpt), cp.float32), cp.zeros((ncol, ngpt), cp.float32),
            cp.zeros((ncol, nlay), cp.float32))
    size = ncol * max(ngpt, nlay)
    get_kernel("rrtmgp_cloud", "rrtmgp_prepare_sw_inputs_fp64")(
        ((size + 255) // 256,), (256,),
        (cp.asarray(albedo), cp.asarray(solar), cp.asarray(mu), *outs,
         np.int32(ncol), np.int32(ngpt), np.int32(nlay)))
    return outs


@requires_gpu
def test_sw_inputs_fp64_handlers_are_the_kernels_derivative_and_transpose():
    import cupy as cp
    from woof.ad.regional.families.rrtmgp_rad.handlers import HANDLERS, JVP_HANDLERS
    from woof.ad.regional.recorder import DEFAULT_OUT_INDICES
    name = "rrtmgp_prepare_sw_inputs_fp64"
    assert DEFAULT_OUT_INDICES[name] == {3, 4, 5}
    bwd, jvp = HANDLERS[name], JVP_HANDLERS[name]
    albedo, solar, mu, ncol, ngpt, nlay = _sw_case()
    released = _released_sw(albedo, solar, mu, ncol, ngpt, nlay)
    pre = (cp.asarray(albedo), cp.asarray(solar), cp.asarray(mu), *released, ncol, ngpt, nlay)

    # float64 build of the same source, tied to the released float32 kernel
    f64 = _sw_double_build()
    size = ncol * max(ngpt, nlay)

    def run64(a, s, m):
        o = (cp.zeros((ncol, ngpt)), cp.zeros((ncol, ngpt)), cp.zeros((ncol, nlay)))
        f64(((size + 255) // 256,), (256,), (a, s, m, *o, np.int32(ncol), np.int32(ngpt), np.int32(nlay)))
        return o

    base = run64(cp.asarray(albedo, cp.float64), cp.asarray(solar, cp.float64), cp.asarray(mu))
    for r, b in zip(released, base):
        assert float(cp.max(cp.abs(r.astype(cp.float64) - b) / cp.maximum(cp.abs(b), 1e-30))) <= 6e-8

    rng = np.random.default_rng(11)
    dx = {0: cp.asarray(rng.standard_normal(ncol)), 1: cp.asarray(rng.standard_normal(ngpt)),
          2: cp.asarray(rng.standard_normal(ncol))}
    tl = jvp({}, pre, {k: v.copy() for k, v in dx.items()})
    # Taylor: the kernel is linear in each input, so the remainder is rounding alone at every size
    x = (cp.asarray(albedo, cp.float64), cp.asarray(solar, cp.float64), cp.asarray(mu))
    for h in (1e-1, 1e-3, 1e-5):
        plus = run64(*(x[i] + h * dx[i] for i in range(3)))
        for oi, o in zip((3, 4, 5), range(3)):
            fd = (plus[o] - base[o]) / h
            err = float(cp.max(cp.abs(fd - tl[oi]))) / float(cp.max(cp.abs(tl[oi])))
            assert err < 1e-9, (h, oi, err)

    # dot test, both sides non-zero
    w = {o: cp.asarray(rng.standard_normal(tuple(tl[o].shape))) for o in (3, 4, 5)}
    lhs = sum(float(cp.sum(tl[o] * w[o])) for o in (3, 4, 5))
    grads = {i: cp.zeros(pre[i].shape, cp.float64) for i in range(6)}
    bwd({}, pre, {o: v.copy() for o, v in w.items()}, grads)
    rhs = sum(float(cp.sum(grads[i] * dx[i])) for i in range(3))
    assert lhs != 0.0 and rhs != 0.0
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) < 1e-12

    # repeatable byte for byte; zero in gives zero out
    grads2 = {i: cp.zeros(pre[i].shape, cp.float64) for i in range(6)}
    bwd({}, pre, {o: v.copy() for o, v in w.items()}, grads2)
    for i in range(3):
        assert bool(cp.all(grads[i].view(cp.uint64) == grads2[i].view(cp.uint64)))
    zeros = {i: cp.zeros(pre[i].shape, cp.float64) for i in range(6)}
    bwd({}, pre, {o: cp.zeros_like(v) for o, v in w.items()}, zeros)
    assert all(not bool(cp.any(zeros[i] != 0)) for i in range(3))
    tz = jvp({}, pre, {k: cp.zeros_like(v) for k, v in dx.items()})
    assert all(not bool(cp.any(tz[o] != 0)) for o in (3, 4, 5))


class _Kernel:
    def __init__(self, name, module_key):
        self.name, self.module_key = name, module_key


@requires_gpu
@pytest.mark.parametrize("name,feature", [("advance_mu_th_msf", "map factors other than 1"),
                                          ("advance_w_phi_msf", "map factors other than 1"),
                                          ("ice_step", "sea ice")])
def test_a_kernel_with_no_handler_stops_the_adjoint_naming_it_and_its_cause(name, feature):
    import cupy as cp
    from woof.ad.regional.recorder import Recorder, RefusedKernel
    rec = Recorder({})
    rec.active = True
    arr = cp.zeros(8, cp.float32)
    with pytest.raises(RefusedKernel) as err:
        rec("before", _Kernel(name, "woof.core.kernels:acoustic"), ((1,), (8,), (arr,)), {})
    assert name in str(err.value) and feature in str(err.value)
    assert not rec._in_hook and rec.op_count == 0


def _capture(handler, outputs=(1, 2)):
    import cupy as cp
    rng = np.random.default_rng(5)
    pre = (cp.asarray(rng.standard_normal(64)), cp.zeros(64), cp.zeros(64))
    return {"kind": "kernel", "module": "fake", "meta": {}, "outputs": list(outputs), "floats": [0, 1, 2],
            "handler": handler, "pre_args": pre, "keys": {0: (1,), 1: (2,), 2: (3,)}}


@requires_gpu
def test_g2_gives_every_written_output_a_cotangent():
    from woof.ad.regional.gates import kernel_dot_tests

    def jvp(meta, pre, t):              # writes outputs 1 and 2; returns only 1 (2 is a flag)
        return {1: 2.0 * t[0]}

    def bwd_wrong(meta, pre, cot, g):   # uses the cotangent of output 2: not the transpose
        g[0] += 2.0 * cot[1]
        if cot.get(2) is not None:
            g[0] += 3.0 * cot[2]

    def bwd_right(meta, pre, cot, g):   # output 2 carries no derivative: its cotangent is dropped
        g[0] += 2.0 * cot[1]

    wrong = kernel_dot_tests({"k": _capture(bwd_wrong)}, {"k": jvp})["k"]
    assert wrong["holds"] is False, wrong        # held (blind) before every written output had one
    right = kernel_dot_tests({"k": _capture(bwd_right)}, {"k": jvp})["k"]
    assert right["holds"] is True and right["relative"] < 1e-14, right


@requires_gpu
def test_g2_fails_a_launched_kernel_with_no_tangent_linear_handler():
    from woof.ad.regional.gates import kernel_dot_tests
    r = kernel_dot_tests({"advance_w_phi_msf": _capture(lambda *a: None)}, {})["advance_w_phi_msf"]
    assert r["holds"] is False
    assert "advance_w_phi_msf" in r["reason"] and "tangent-linear" in r["reason"]
    assert "map factors" in r["reason"]
