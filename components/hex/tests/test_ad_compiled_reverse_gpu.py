# SPDX-License-Identifier: Apache-2.0
"""The EXPERIMENTAL compiled reverse on a card: nothing of the engine outlives it, and (with a real start named by
WOOF_HEX_COMPILED_GRID and WOOF_HEX_COMPILED_INIT) the forward is byte-identical before and after an adjoint in one
process and in a fresh process, and the door's dot, repeat and zero tests pass."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card: these checks need one
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

from woof.hex.ad.compiled import engine as E   # noqa: E402
from woof.hex.ad.compiled.kernels import mpas_dycore_ad, mpas_v841_fast_gather as fg   # noqa: E402

TREE = Path(__file__).resolve().parents[1]


class _Dycore:
    def __init__(self):
        self.cp = cp


class _Cache:
    engine = None


def test_observing_restores_the_dycore_on_an_exception():
    dyc, cache = _Dycore(), _Cache()
    with E.NativeCompiledAdjointEngine() as eng:
        with pytest.raises(KeyError):
            with E.observing(dyc, cache, eng):
                assert isinstance(dyc.cp, E.ObservingCupyProxy) and cache.engine is eng
                raise KeyError("planted")
        assert dyc.cp is cp and cache.engine is None and not eng.active and not eng.tl_active
    assert eng.closed and E._OPEN_ENGINE is None


def test_nothing_of_the_engine_outlives_it():
    a = cp.arange(12, dtype=cp.int32).reshape(6, 2)
    eng = E.NativeCompiledAdjointEngine(cells_on_edge=a, max_edges=6)
    assert fg._MESH_CACHE is eng.mesh_cache and fg._MESH_CACHE.active_cells_on_edge is a
    with pytest.raises(RuntimeError, match="already open"):
        E.NativeCompiledAdjointEngine()
    mpas_dycore_ad._MOD_CACHE["x"] = object()
    eng.close()
    assert getattr(fg._MESH_CACHE, "active_cells_on_edge", None) is None
    assert not mpas_dycore_ad._MOD_CACHE and E._OPEN_ENGINE is None
    assert not (fg._FAST_MODS or fg._FAST_MODS2 or fg._FAST_MODS3 or fg._FAST_MODS4)   # the modules are per card and type
    assert eng.registry == {}
    E.NativeCompiledAdjointEngine().close()   # a second engine opens once the first is closed


def test_taped_rules_with_host_offload_are_refused_by_name():
    """120 km, 2026-11-26: the taped rules with host offload stopped on KeyError 22 in the reverse sweep."""
    with pytest.raises(ValueError, match="do not run with host offload"):
        E.NativeCompiledAdjointEngine(offload_intermediates=True, use_fast_gather=False)
    E.NativeCompiledAdjointEngine(offload_intermediates=True).close()   # nothing of the refused one is left open


def test_no_gather_reverse_is_off_the_dispatch_and_every_limiter_takes_the_forward_branches():
    """Every FCT limiter's tangent and gather reverse take their branches from the forward's float output
    (2026-11-26): no kernel is held off the gather dispatch."""
    assert fg.GATHER_OFF == frozenset()
    assert E._FWD_BRANCH_OUT_INDICES == {"fct_horizontal_low_order_scale_elem_v841": (12, 13),
                                         "fct_finish_elem_v841": (14,), "fct_vertical_low_order_v841": (10,)}


def test_a_taped_kernel_under_host_offload_gets_its_output_only_arguments(monkeypatch):
    """The taped rule of a kernel off the dispatch reads every array argument, output-only ones included; under host
    offload they were dropped (KeyError 22 at mpas_dycore_ad.py:429, 2026-11-26)."""
    name = "fct_vertical_low_order_v841"
    monkeypatch.setattr(fg, "GATHER_OFF", frozenset({name}))
    seen = {}

    class Entry:
        active_in_indices = (0,)
        active_out_indices = (1,)

        def bwd(self, inputs_dev, cots, meta, precision="f32"):
            seen["inputs"] = sorted(inputs_dev)
            return {0: cots[1].astype(cp.float64)}

    x = cp.arange(8, dtype=cp.float32)
    y = cp.zeros(8, dtype=cp.float32)            # written by the launch only: an output-only argument

    def kernel(grid, block, args, **kw):
        args[1][...] = args[0] * 2

    with E.NativeCompiledAdjointEngine(registry={name: Entry()}, offload_intermediates=True) as eng:
        eng.protect_state({"x": x})
        eng.active = True
        eng.record_cuda_launch(kernel, name, (1,), (8,), (x, y), {})
        eng.active = False
        eng.add_grad(y, cp.ones(8))
        eng.reverse_all()
        assert seen["inputs"] == [0, 1]
        assert float(eng.grad_view(x, create=False).sum()) == 8.0


def test_an_exception_mid_backward_gives_the_card_memory_back():
    """15 km, 2026-11-26: after an out-of-memory in the backward the process still held 100.8 GB and every later phase
    failed. An exception raised inside the reverse sweep must leave the pool's used bytes where they were before."""
    import gc
    pool = cp.get_default_memory_pool()
    x = cp.ones(1 << 22, dtype=cp.float32)
    cp.cuda.Stream.null.synchronize()
    gc.collect()
    before = pool.used_bytes()
    with pytest.raises(RuntimeError, match="planted"):
        with E.NativeCompiledAdjointEngine() as eng:
            eng.add_grad(x, cp.ones(x.shape))                      # a 32 MiB gradient buffer
            sid = eng.tape.snapshot_before_write(int(x.data.ptr), x.nbytes)

            def boom():
                raise KeyError("planted")
            eng.tape.record_op("boom", boom, snapshot_ids=(sid,))
            assert pool.used_bytes() > before
            eng.reverse_all()
    gc.collect()
    cp.cuda.Stream.null.synchronize()
    assert eng.closed and E._OPEN_ENGINE is None
    assert pool.used_bytes() <= before, (pool.used_bytes(), before)


def test_the_double_tangent_calls_a_rule_without_the_forward_outputs_word():
    """60 km door with --reverse-precision f64 (a rented machine, 2026-11-26): the tangent passed fwd_outputs to every rule, and
    the analytical rules (acoustic_prepare and the rest) have no such word: TypeError before the first dot."""
    seen = []

    class Entry:
        active_in_indices = (0,)
        active_out_indices = (1,)
        inout_indices = ()

        def jvp(self, inputs_dev, tangents_dev, meta, precision="f32"):   # no fwd_outputs word
            seen.append(precision)
            return {1: tangents_dev[0] * 2}

    x = cp.arange(4, dtype=cp.float32)
    y = cp.zeros(4, dtype=cp.float32)

    def kernel(grid, block, args, **kw):
        args[1][...] = args[0] * 2

    for precision in ("f32", "f64"):
        with E.NativeCompiledAdjointEngine(registry={"acoustic_prepare_v841": Entry()}, precision=precision) as eng:
            eng.set_tl(x, cp.ones(4))
            eng.tl_active = True
            eng.record_cuda_launch(kernel, "acoustic_prepare_v841", (1,), (4,), (x, y), {})
            eng.tl_active = False
            assert float(eng.tl_view(y).sum()) == 8.0
    assert seen == ["f32", "f64"]


def test_the_tape_restores_overwritten_buffers_last_first():
    from woof.hex.ad.compiled.tape import StepTape
    x = cp.arange(8, dtype=cp.float32)
    t = StepTape(max_vram_bytes=16)   # the second snapshot spills to pinned host memory
    seen = []
    s0 = t.snapshot_before_write(int(x.data.ptr), x.nbytes)
    x += 1
    t.record_op("a", lambda: seen.append(("a", cp.asnumpy(x).tolist())), snapshot_ids=(s0,))
    s1 = t.snapshot_before_write(int(x.data.ptr), x.nbytes)
    x *= 2
    t.record_op("b", lambda: seen.append(("b", cp.asnumpy(x).tolist())), snapshot_ids=(s1,))
    assert t.n_snapshots_host == 2 and t.n_snapshots_vram == 0
    t.reverse_all()
    assert seen == [("b", [float(v + 1) for v in range(8)]), ("a", [float(v) for v in range(8)])]
    t.close()


_GRID = os.environ.get("WOOF_HEX_COMPILED_GRID")
_INIT = os.environ.get("WOOF_HEX_COMPILED_INIT")
real = pytest.mark.skipif(not (_GRID and _INIT), reason="needs WOOF_HEX_COMPILED_GRID and WOOF_HEX_COMPILED_INIT")


@real
def test_forward_bytes_unchanged_by_the_adjoint(tmp_path):
    r = subprocess.run([sys.executable, str(TREE / "tools" / "ad" / "compiled_reverse_forward_bytes.py"),
                        "--grid", _GRID, "--init", _INIT, "--out", str(tmp_path), "--steps", "2"],
                       capture_output=True, text=True)
    print(r.stdout, r.stderr[-4000:])
    assert r.returncode == 0 and "ALL 0 BYTES" in r.stdout


@real
def test_the_door_passes_on_the_real_start(tmp_path):
    from woof.hex.ad.compiled import door as cd
    if cd.COMPILED_REFUSED:
        pytest.skip("--reverse compiled is refused at the door in this release")
    r = subprocess.run([sys.executable, "-m", "woof.hex", "adjoint-test", "--reverse", "compiled", "--dycore-only",
                        "--grid", _GRID, "--init", _INIT, "--out", str(tmp_path)], capture_output=True, text=True)
    print(r.stdout, r.stderr[-4000:])
    assert r.returncode == 0 and "--reverse compiled: PASS" in r.stdout


#: the kernels whose gather reverse was ported or found wrong on real arguments (2026-11-26)
CHECKED_GATHERS = ("recover_terrain_w_f32", "fct_vertical_low_order_v841",
                   "fct_horizontal_low_order_scale_elem_v841", "fct_finish_elem_v841")
#: off the dispatch, but read correct on real arguments: their gather may agree with the taped rule
OFF_BUT_CORRECT: tuple[str, ...] = ()   # none: every checked gather must agree with its taped rule


def _real_case(steps: int = 1):
    import argparse as _ap
    import numpy as np
    from woof.hex.ad.compiled import door as cd
    from woof.hex.ad.compiled.dycore import PROG_KEYS
    args = _ap.Namespace(grid=_GRID, init=_INIT, dt=None, dycore_levels=None, steps=steps)
    dycore, cache, base, _dt, _lev = cd._build(args)
    rng = np.random.default_rng(20261126)
    cot, dx = {}, {}
    for k in PROG_KEYS:
        a = base[k].astype(np.float64)
        sc = max(float(np.std(a)), 1e-4)
        cot[k] = rng.standard_normal(a.shape) / sc
        dx[k] = (rng.standard_normal(a.shape) * np.maximum(a, 0.0) * (a > 1e-5) if k == "scalars"
                 else rng.standard_normal(a.shape) * sc)
    return dycore, cache, base, cot, dx, PROG_KEYS


@real
def test_each_gather_reverse_against_its_taped_rule_on_real_arguments(monkeypatch):
    """On the real start (with its zero-tracer cells), in double: with one kernel on its gather reverse and the same
    kernel on its taped rule, the whole-step gradient agrees to 1e-8 for every checked kernel. The FCT limiters'
    taped rules take their branches from the forward's float output, as their tangents and gathers do (a 96 GB
    card, 2026-11-30: before they did, fct_horizontal_low_order_scale_elem_v841 parted at 1.22e-02). The whole step
    with every checked kernel taped held 37,164 MiB of that card: this test needs a card above 32 GB; the per-launch
    check below fits a 32 GB card."""
    import numpy as np
    dycore, cache, base, cot, dx, keys = _real_case()
    shipped = set(fg.GATHER_OFF)

    def grads(off):
        monkeypatch.setattr(fg, "GATHER_OFF", frozenset(off))
        g, info = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, 1, cot, offload_intermediates=True,
                                                      precision="f64")
        assert not info["unhandled_kernels"] and info["n_nan"] == 0
        return g

    taped_all = grads(shipped | set(CHECKED_GATHERS))
    norm = np.sqrt(sum(float(np.sum(taped_all[k] ** 2)) for k in keys))
    for name in CHECKED_GATHERS:
        g = grads((shipped | set(CHECKED_GATHERS)) - {name})   # only this kernel on its gather reverse
        rel = np.sqrt(sum(float(np.sum((g[k] - taped_all[k]) ** 2)) for k in keys)) / norm
        if name in OFF_BUT_CORRECT:
            continue
        if name in shipped:
            assert rel > 1e-8, f"{name}: its gather reverse now agrees ({rel:.2e}); take it back on the dispatch"
        else:
            assert rel <= 1e-8, f"{name}: gather against taped {rel:.2e}"


def _branch_kernel_launches():
    """Every launch of the FCT branch kernels in one recorded step on the real start: its arguments as they were
    before the launch, and the forward's float outputs after it (host copies)."""
    import argparse as _ap
    import numpy as np
    from woof.hex.ad.compiled import door as cd
    names = set(E._FWD_BRANCH_OUT_INDICES)
    dycore, cache, base, _dt, _lev = cd._build(_ap.Namespace(grid=_GRID, init=_INIT, dt=None, dycore_levels=None,
                                                            steps=1))
    launches = []

    class Capture(E.NativeCompiledAdjointEngine):
        def record_cuda_launch(self, kernel_fn, kname, grid, block, kargs, kwargs):
            name = E.canonical_kernel(kname)
            if not self.active or name not in names:
                return kernel_fn(grid, block, kargs, **kwargs)
            outs = tuple(self.registry[name].active_out_indices)
            pre = [cp.asnumpy(x) if isinstance(x, cp.ndarray) else x for x in kargs]
            res = kernel_fn(grid, block, kargs, **kwargs)
            launches.append((name, grid, block, pre, {oi: cp.asnumpy(kargs[oi]) for oi in outs}))
            return res

    with Capture() as eng:
        E.restore_dycore_state(dycore, base, rebuild_saved=True)
        with E.observing(dycore, cache, eng):
            eng.active = True
            dycore.atmosphere.saved = dycore._rebuild_saved_diagnostics()
            dycore.atmosphere = dycore.step_device().atmosphere
            cp.cuda.Stream.null.synchronize()
            eng.active = False
    return launches


@real
def test_each_branch_kernels_taped_rule_is_its_gather_on_real_launch_arguments():
    """Real 120 km launch arguments, in double (2026-11-30): each FCT limiter's taped rule, called as the engine
    calls it (with the forward's outputs), equals its gather reverse to 1e-8, and both are the transpose of the
    tangent to 1e-12 on every launch. Before the taped rules took the forward's branches, the horizontal scale's
    parted from its gather by 3.5e-02 and the finish's by 7.2e-03 on these launches. Fits a 32 GB card."""
    import numpy as np
    reg = mpas_dycore_ad.load_registry()
    launches = _branch_kernel_launches()
    assert {n for n, *_ in launches} == set(E._FWD_BRANCH_OUT_INDICES)
    for name, grid, block, pre, post in launches:
        kargs = [cp.asarray(x) if isinstance(x, np.ndarray) else x for x in pre]
        entry = reg[name]
        meta = E.NativeCompiledAdjointEngine._build_meta(None, grid, block, kargs, {})
        rng = np.random.default_rng(20261130)
        cots = {oi: cp.asarray(rng.standard_normal(v.shape)) for oi, v in post.items()}
        fwd = {oi: cp.asarray(post[oi]) for oi in E._FWD_BRANCH_OUT_INDICES[name]}
        acc = {}

        def add(arr, g):
            acc[id(arr)] = acc[id(arr)] + g if id(arr) in acc else g.astype(cp.float64, copy=True)
        assert fg.dispatch_fast_gather_bwd(name, kargs, cots, add, None, fwd_outputs=fwd,
                                           mesh_cache=fg.MeshTransposeCache())
        gather = {i: acc[id(x)] for i, x in enumerate(kargs) if isinstance(x, cp.ndarray) and id(x) in acc}
        inputs = {i: x for i, x in enumerate(kargs) if isinstance(x, cp.ndarray)}
        mpas_dycore_ad.clear_tape_pool()
        taped = entry.bwd(inputs, cots, meta, precision="f64", fwd_outputs=fwd)
        mpas_dycore_ad.clear_tape_pool()
        cp.get_default_memory_pool().free_all_blocks()
        num = sum(float(cp.sum((taped[i] - gather[i]) ** 2)) for i in gather)
        den = sum(float(cp.sum(gather[i] ** 2)) for i in gather)
        rel = (num / den) ** 0.5
        assert rel <= 1e-8, f"{name}: taped rule against gather {rel:.2e}"
        dx = {i: cp.asarray(rng.standard_normal(kargs[i].shape)) * max(float(cp.std(kargs[i])), 1e-30)
              for i in gather}
        dout = entry.jvp(inputs, dx, meta, precision="f64", fwd_outputs=fwd)
        lhs = sum(float(cp.sum(dout[oi] * cots[oi])) for oi in cots)
        for label, g in (("gather", gather), ("taped", taped)):
            rhs = sum(float(cp.sum(g[i] * dx[i])) for i in gather)
            assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) <= 1e-12, (name, label, lhs, rhs)
        del kargs, inputs, gather, taped, dout, dx, cots, fwd, acc
        cp.get_default_memory_pool().free_all_blocks()


@real
def test_the_true_double_whole_step_transpose_on_the_real_start():
    import numpy as np
    dycore, cache, base, cot, dx, keys = _real_case()
    g, _ = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, 1, cot, offload_intermediates=True,
                                               precision="f64")
    dy, _ = E.run_dycore_whole_step_tl(dycore, cache, base, dx, n_steps=1, precision="f64")
    lhs = sum(float(np.sum(dy[k] * cot[k])) for k in keys)
    rhs = sum(float(np.sum(g[k] * dx[k])) for k in keys)
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) <= 1e-10


def test_a_gradient_destination_for_a_host_offloaded_token():
    """The gather reverses' destination check takes an engine token (host offload) as well as an array: before the
    fix, buf() of a token raised AttributeError ('_BufToken' object has no attribute 'device')."""
    tok = E._BufToken(bid=1, elem_off=0, shape=(4, 3), dtype=cp.dtype(cp.float32), strides=(12, 4), root_size=12,
                      size=12)
    dest = cp.zeros((4, 3), dtype=cp.float64)
    ctx = fg._DirectGradCtx(lambda arr, create=False: dest, lambda arr, g: None, cp.float64)
    assert ctx.buf(tok) is dest
