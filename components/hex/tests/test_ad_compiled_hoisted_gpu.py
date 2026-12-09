# SPDX-License-Identifier: Apache-2.0
"""--compiled-dycore-kernels hoisted (EXPERIMENTAL, off by default) on a card: the hoisted reverses compile with NVRTC
to binary32 only, and (with a real start named by WOOF_HEX_COMPILED_GRID and WOOF_HEX_COMPILED_INIT) they are the
transpose of the stock tangent, give the stock reverse's gradient to binary32 rounding in the card tape and in host
offload, and the primal-read table (PRIMAL_READ_INDICES) leaves out no input a reverse reads: with every left-out
input given to the reverse as NaN, the gradient holds no NaN, and a row with a read input taken out makes NaN."""
from __future__ import annotations

import os

import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card: these checks need one
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

import numpy as np   # noqa: E402

from woof.hex.ad.compiled import engine as E   # noqa: E402
from woof.hex.ad.compiled.kernels import mpas_v841_hoisted as H   # noqa: E402

#: the bar of the hoisted gradient against the stock one, block by block: the f32 dot bar (door.DOT_BARS["f32"])
BAR = 1e-4


def test_the_hoisted_kernels_compile_to_binary32_only():
    """NVRTC's PTX of the hoisted kernels for the card in hand holds no binary64 instruction."""
    from cupy_backends.cuda.libs import nvrtc
    arch = f"--gpu-architecture=compute_{cp.cuda.Device().compute_capability}"
    prog = nvrtc.createProgram(H.SOURCE.read_text(encoding="utf-8"), "mpas_v841_hoisted_ad.cu", [], [])
    try:
        nvrtc.compileProgram(prog, [arch, *H.COMPILE_OPTIONS])
        ptx = nvrtc.getPTX(prog)
    finally:
        nvrtc.destroyProgram(prog)
    text = ptx.decode() if isinstance(ptx, bytes) else ptx
    f64 = [ln for ln in text.splitlines() if ".f64" in ln and not ln.strip().startswith("//")]
    assert f64 == [], f64[:5]
    for name in H.HOISTED_KERNELS.values():
        assert f".entry {name}(" in text, name
    H.release_module_state()


_GRID = os.environ.get("WOOF_HEX_COMPILED_GRID")
_INIT = os.environ.get("WOOF_HEX_COMPILED_INIT")
real = pytest.mark.skipif(not (_GRID and _INIT), reason="needs WOOF_HEX_COMPILED_GRID and WOOF_HEX_COMPILED_INIT")

_CASE: dict = {}


def _real_case():
    if not _CASE:
        import argparse as _ap
        from woof.hex.ad.compiled import door as cd
        from woof.hex.ad.compiled.dycore import PROG_KEYS
        args = _ap.Namespace(grid=_GRID, init=_INIT, dt=None, dycore_levels=None, steps=1)
        dycore, cache, base, _dt, _lev = cd._build(args)
        rng = np.random.default_rng(20261207)
        cot, dx = {}, {}
        for k in PROG_KEYS:
            a = base[k].astype(np.float64)
            sc = max(float(np.std(a)), 1e-4)
            cot[k] = rng.standard_normal(a.shape) / sc
            dx[k] = (rng.standard_normal(a.shape) * np.maximum(a, 0.0) * (a > 1e-5) if k == "scalars"
                     else rng.standard_normal(a.shape) * sc)
        _CASE.update(dycore=dycore, cache=cache, base=base, cot=cot, dx=dx, keys=PROG_KEYS)
    c = _CASE
    return c["dycore"], c["cache"], c["base"], c["cot"], c["dx"], c["keys"]


def _adjoint(kernels: str, *, offload: bool, poison: bool = False):
    dycore, cache, base, cot, _dx, _keys = _real_case()
    return E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, 1, cot, precision="f32", grad_precision="f32",
                                               use_fast_gather=True, offload_intermediates=offload,
                                               dycore_kernels=kernels, prune_poison=poison)


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-300))


@real
@pytest.mark.parametrize("offload", [False, True], ids=["card-tape", "host-offload"])
def test_the_hoisted_gradient_is_the_stock_gradient(offload):
    """Every state block within the f32 dot bar of the stock (gather) reverse; every hoisted kernel the step launches
    ran; no NaN. With host offload, inputs the table leaves out were not copied (pruned_inputs > 0)."""
    gs, info_s = _adjoint("stock", offload=offload)
    gh, info_h = _adjoint("hoisted", offload=offload)
    rel = {k: _rel(gh[k], gs[k]) for k in gs}
    print("hoisted against stock:", rel, info_h.get("hoisted_hits_by_kernel"))
    assert info_h["n_nan"] == 0 and info_s["n_nan"] == 0
    assert max(rel.values()) <= BAR, rel
    launched = set(info_h["hoisted_hits_by_kernel"])
    assert launched and launched <= set(H.HOISTED_KERNELS)
    assert info_h["hoisted_hits"] > 0
    if offload:
        assert info_h["pruned_inputs"] > 0 and info_h["pruned_bytes"] > 0


@real
def test_no_reverse_reads_an_input_the_table_leaves_out():
    """THE BREAKAGE THIS CATCHES: a row of PRIMAL_READ_INDICES missing an input its reverse reads. Every left-out
    input reaches the reverse as NaN; any read of one puts NaN in the gradient. The poisoned gradient must hold no NaN
    and equal the unpoisoned one to the bar."""
    gp, info_p = _adjoint("hoisted", offload=True, poison=True)
    gh, _ = _adjoint("hoisted", offload=True)
    assert info_p["pruned_inputs"] > 0
    assert info_p["n_nan"] == 0, info_p
    assert max(_rel(gp[k], gh[k]) for k in gh) <= BAR


@real
def test_the_poison_test_bites_on_a_row_missing_a_read_input(monkeypatch):
    """The check above fails when it should: with ru (argument 8) taken out of theta_edge_flux_hoist_f32's row, whose
    reverse reads it, the poisoned gradient holds NaN."""
    row = dict(H.PRIMAL_READ_INDICES)
    row["theta_edge_flux_hoist_f32"] = frozenset({6, 7, 9})
    monkeypatch.setattr(H, "PRIMAL_READ_INDICES", row)
    _g, info = _adjoint("hoisted", offload=True, poison=True)
    assert info["n_nan"] > 0


@real
def test_the_hoisted_adjoint_is_the_transpose_of_the_stock_tangent():
    """The dot test <TL dx, w> = <dx, AD w>: the stock binary32 tangent against the hoisted adjoint, within the f32
    dot bar."""
    dycore, cache, base, cot, dx, keys = _real_case()
    gh, _ = _adjoint("hoisted", offload=False)
    dy, _ = E.run_dycore_whole_step_tl(dycore, cache, base, dx, n_steps=1, precision="f32")
    lhs = sum(float(np.sum(dy[k] * cot[k])) for k in keys)
    rhs = sum(float(np.sum(gh[k] * dx[k])) for k in keys)
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    print(f"dot: {lhs:.10e} {rhs:.10e} rel {rel:.3e}")
    assert rel <= BAR
