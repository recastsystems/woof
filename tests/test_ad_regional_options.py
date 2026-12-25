"""The regional adjoint takes no derivative-only option unless asked, and refuses bad values by name.

Breakage this prevents: an option left on by default would change every
gradient a user asks for without saying so; a negative or unknown value would
run a derivative nobody defined.  The exact path must also stay the exact
path's arithmetic: the limiter smoothing is added beside the engine's own
limiter decision, not in place of it.
"""
import pathlib
import subprocess
import sys

import pytest

from woof.ad.regional import options
from woof.ad.regional.options import Regularisation

HERE = pathlib.Path(__file__).resolve().parents[1]
DIFF6 = HERE / "woof" / "ad" / "regional" / "families" / "diff_lbc" / "diff6_lbc_ad.cu"


def test_every_option_is_off_by_default():
    r = Regularisation()
    assert r.diff6_limiter_width == 0.0
    assert r.cloud_fraction == "live"
    assert r.trace_ice == 0.0
    assert not r.active
    assert options.current() == r


@pytest.mark.parametrize("kw", [{"diff6_limiter_width": -1.0}, {"diff6_limiter_width": float("nan")},
                                {"diff6_limiter_width": float("inf")}, {"cloud_fraction": "frozen"},
                                {"trace_ice": -1e-6}, {"trace_ice": float("nan")}])
def test_bad_values_are_refused_by_name(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        Regularisation(**kw)


def test_use_puts_options_in_force_and_restores_them():
    on = Regularisation(diff6_limiter_width=2.0, cloud_fraction="held")
    assert on.active
    with options.use(on):
        assert options.current() is on
        with options.use(None):
            assert not options.current().active
        assert options.current() is on
    assert not options.current().active


def _frozen_network(ice, seed):
    """A stand-in for the frozen network's handlers: rate = a(ice) * ice + 2 * vapour per cell, a() as steep at a trace."""
    np = pytest.importorskip("numpy")

    def slope(x):
        return np.where(x < 1e-6, 1e6, 10.0)

    def bwd(meta, pre, cot, grads):
        if grads.get(0) is not None:
            grads[0] += slope(pre[0]) * cot[2]
        if grads.get(8) is not None:
            grads[8] += 2.0 * cot[2]

    def jvp(meta, pre, tan):
        zero = np.zeros_like(pre[0])
        return {2: slope(pre[0]) * tan.get(0, zero) + 2.0 * tan.get(8, zero)}
    return bwd, jvp


def test_the_trace_ice_option_moves_only_the_ice_derivative_of_trace_cells_and_stays_a_transpose(monkeypatch):
    # Breakage it prevents: the exact derivative to a trace of cloud ice is that of its 1.8e14 crystals a kilogram, and
    # a 150-step moist window multiplies it to 6e10 where the forecast changes by 408 (one 3 km case, both precisions).
    pytest.importorskip("cupy")
    import numpy as np
    from woof.ad.regional.families.thompson_mp import handlers as H
    monkeypatch.setattr(H, "cp", np)
    rng = np.random.default_rng(4)
    ice = np.array([0.0, 1e-9, 9e-7, 1e-6, 1e-4], dtype=np.float32)
    pre = [ice] + [None] * 8
    cot = {2: rng.standard_normal(5)}
    tan = {0: rng.standard_normal(5), 8: rng.standard_normal(5)}
    base_b, base_j = _frozen_network(ice, 0)
    bwd, jvp = H._trace_ice_bwd(base_b), H._trace_ice_jvp(base_j)

    def reverse(fn):
        g = {0: np.full(5, 0.5), 8: np.zeros(5)}
        fn(None, pre, cot, g)
        return {0: g[0] - 0.5, 8: g[8]}
    exact = reverse(base_b)
    off = reverse(bwd)
    assert all(np.array_equal(off[k], exact[k]) for k in exact)
    with options.use(Regularisation(trace_ice=1e-6)):
        on, fwd = reverse(bwd), jvp(None, pre, tan)
    assert np.allclose(on[0], 10.0 * cot[2]) and np.array_equal(on[8], exact[8])
    assert np.dot(fwd[2], cot[2]) == pytest.approx(np.dot(on[0], tan[0]) + np.dot(on[8], tan[8]), rel=1e-12)
    assert np.array_equal(pre[0], ice)


def test_the_trace_ice_option_keeps_every_other_gradient_in_the_recorders_own_map(monkeypatch):
    # Breakage it prevents: the recorder hands a handler a map that makes its entries on demand. A copy of it is empty, and
    # the option then lost the derivative to temperature and vapour (75 steps: -0.05 for the forecast's -15.4).
    pytest.importorskip("cupy")
    from types import SimpleNamespace
    import numpy as np
    from woof.ad.regional import recorder as R
    from woof.ad.regional.families.thompson_mp import handlers as H
    monkeypatch.setattr(H, "cp", np)
    monkeypatch.setattr(R, "cp", np)
    ice = np.array([0.0, 1e-9, 1e-6, 1e-4], dtype=np.float32)
    pre, cot = [ice] + [None] * 8, {2: np.array([1.0, -2.0, 3.0, 0.5])}
    base = _frozen_network(ice, 0)[0]

    def reverse(fn):
        held = {0: np.full(4, 0.5), 8: np.zeros(4)}
        rec = SimpleNamespace(_const_bids=frozenset(), grad_dtype=np.float64, _gview=lambda r: held[r.bid])
        live = {i: SimpleNamespace(bid=i, c_contig=True, shape=(4,)) for i in held}
        fn(None, pre, cot, R._DirectGradMap(rec, live))
        return held
    exact = reverse(base)
    with options.use(Regularisation(trace_ice=1e-6)):
        on = reverse(H._trace_ice_bwd(base))
    assert np.array_equal(on[8], exact[8]) and np.array_equal(on[8], 2.0 * cot[2])
    assert np.allclose(on[0], 0.5 + 10.0 * cot[2])


def _copying_trace_ice(base):
    """``--trace-ice`` as first written (10983414071): it hands on a copy of the gradient map."""
    from woof.ad.regional.families.thompson_mp import handlers as H
    import numpy as np

    def _bwd(meta, pre, cot, grads):
        small, raised = H._trace_split(pre)
        target = grads[0]
        own, above = np.zeros_like(target), np.zeros_like(target)
        base(meta, pre, cot, {**grads, 0: own})
        base(meta, raised, cot, {0: above})
        target += np.where(small, above, own)
    return _bwd


@pytest.mark.parametrize("copies", [False, True], ids=["as it is", "as first written"])
def test_the_per_kernel_dot_test_hands_a_handler_the_map_a_window_hands_it(monkeypatch, copies):
    # Breakage it prevents: `woof adjoint-test` passed with a reverse that lost the gradient to temperature and vapour in
    # every window, because the test handed it a plain dict that held all its entries.
    pytest.importorskip("cupy")
    import numpy as np
    from woof.ad.regional import gates, precision, recorder as R
    from woof.ad.regional.families.thompson_mp import handlers as H

    class Host(np.ndarray):
        def get(self):
            return np.asarray(self)
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(H, "cp", np)
    monkeypatch.setattr(R, "cp", np)
    ice = np.array([0.0, 1e-9, 1e-6, 1e-4], dtype=np.float32).view(Host)
    vapour = np.array([1e-3, 2e-3, 3e-3, 4e-3], dtype=np.float32).view(Host)
    pre = (ice, None, np.zeros(4, dtype=np.float32).view(Host), None, None, None, None, None, vapour)
    bwd, jvp = _frozen_network(ice, 0)
    handler = _copying_trace_ice(bwd) if copies else H._trace_ice_bwd(bwd)
    cap = {"kind": "kernel", "module": "thompson", "meta": {}, "outputs": [2], "floats": [0, 8], "handler": handler,
           "pre_args": pre}
    with options.use(Regularisation(trace_ice=1e-6)), precision.use("f64"):
        row = gates._kernel_dot_test_row(cap, "network", {"network": H._trace_ice_jvp(jvp)}, None,
                                         np.random.default_rng(3), against_double=False)
    assert row["holds"] is not copies, row


def test_the_trace_ice_option_says_when_it_has_nothing_to_act_on():
    from types import SimpleNamespace
    pytest.importorskip("numpy")
    from woof.ad.regional.door import inert_options
    reg = Regularisation(trace_ice=1e-6)
    assert inert_options(reg, SimpleNamespace(mp_physics=8)) == []
    assert "mp_physics = 1" in inert_options(reg, SimpleNamespace(mp_physics=1))[0]


def test_the_sensitivity_command_takes_thompsons_traces_of_ice_at_a_finite_amount_unless_told_otherwise():
    import argparse
    from types import SimpleNamespace
    from woof.ad import cli
    p = argparse.ArgumentParser(prog="woof")
    cli.register_cli(p.add_subparsers(dest="command"))
    ask = ["sensitivity", "storm48-real", "--steps", "75", "--measure", "thp"]
    assert p.parse_args(ask).trace_ice is None                              # the case decides
    assert p.parse_args(ask + ["--trace-ice", "0"]).trace_ice == 0.0         # the exact derivative
    assert p.parse_args(["adjoint-test", "storm48-real"]).trace_ice == 0.0   # this command tests the exact one
    mine = Regularisation(cloud_fraction="held")
    thompson = options.sensitivity_default(mine, SimpleNamespace(mp_physics=8))
    assert thompson.trace_ice == options.TRACE_ICE == 1e-6 and thompson.cloud_fraction == "held"
    assert options.sensitivity_default(mine, SimpleNamespace(mp_physics=1)) is mine
    assert not options.sensitivity_default(None, SimpleNamespace(mp_physics=28)).active


def test_the_limiter_smoothing_sits_beside_the_engines_decision():
    src = DIFF6.read_text(encoding="utf-8")
    # the six derivative kernels take the width; with it at 0 the weight of a dropped face is 0
    assert src.count("double reg_diff6_width)") == 6
    assert "if (!(w > 0.0)) return 0.0;" in src
    assert "return act ? v : (lim > 0.0 ? lim * v : 0.0);" in src
    # the engine's own limiter decision is still taken in single precision, as the forward takes it
    assert "if (dfx0_f * (FX(0) - FX(-1)) <= 0.0f) act_x0 = false;" in src


def test_the_door_refuses_a_negative_width_in_one_line():
    proc = subprocess.run([sys.executable, "-m", "woof", "sensitivity", "storm32", "--steps", "1",
                           "--measure", "thp", "--diff6-limiter-width", "-1"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2
    assert "diff6_limiter_width must be a finite number >= 0" in proc.stdout
    assert "Traceback" not in proc.stderr


def test_the_kernel_self_test_refuses_the_regional_options():
    proc = subprocess.run([sys.executable, "-m", "woof", "adjoint-test", "--kernels", "--cloud-fraction", "held"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2
    assert "belong to a regional case" in proc.stdout


@pytest.mark.parametrize("real", ["f64", "f32"])
def test_every_regional_derivative_module_compiles_without_contraction_in_fast_mode(monkeypatch, real):
    # Breakage it prevents: a derivative module compiled with multiply-adds contracted, so its tangent-linear
    # (ad::Dual, fused) and its adjoint (the ad::RevVar tape or a hand-written reverse sweep, two roundings)
    # linearise about primals a few ULPs apart. Fast mode drops --fmad=false at the compile boundary unless the
    # unit carries the marker; the forecast's own kernels never carry it, so they still contract.
    cp = pytest.importorskip("cupy")
    import importlib
    import re
    from woof import cuda_subnormals, numerics
    from woof.ad.regional import precision
    kernel_manifest = importlib.import_module("woof.certify.kernel_manifest")
    from woof.ad.regional.families import NO_CONTRACTION
    from woof.ad.regional.families.acoustic_adv import (acoustic_col_ad, acoustic_simple_ad, acoustic_uv_ad,
                                                         advection_ad, pd_advection_ad)
    from woof.ad.regional.families.diff_lbc import handlers as diff_lbc
    from woof.ad.regional.families.dycore_core import handlers as dycore
    from woof.ad.regional.families.elementwise_glue import handlers as elementwise
    from woof.ad.regional.families.lbc_outflow import handlers as lbc_outflow
    from woof.ad.regional.families.les import handlers as les
    from woof.ad.regional.families.pbl_sfclay_noah import handlers as pbl
    from woof.ad.regional.families.rrtmgp_rad import handlers as rrtmgp
    from woof.ad.regional.families.thompson_mp import handlers as thompson
    seen = []

    class _Module:
        def __init__(self, code=None, options=(), **kw):
            seen.append(tuple(options))

        def compile(self):
            pass

        def get_function(self, name):
            return name

    monkeypatch.setattr(cp, "RawModule", _Module)
    monkeypatch.setattr(kernel_manifest, "record_module", lambda *a, **k: None)
    monkeypatch.setattr(cuda_subnormals, "install", lambda *a, **k: None)
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.setattr(rrtmgp, "_MOD_CACHE", {})
    monkeypatch.setattr(pbl, "_MODULE_CACHE", {})
    monkeypatch.setattr(pbl, "_SFCDIAGS_MOD", {})
    monkeypatch.setattr(thompson, "_MODULE", {})
    monkeypatch.setattr(dycore, "_BWD_MOD", {})
    monkeypatch.setattr(dycore, "_JVP_MOD", {})
    monkeypatch.setattr(acoustic_col_ad, "_MODS", {})
    for m in (acoustic_simple_ad, acoustic_uv_ad, advection_ad, pd_advection_ad):
        monkeypatch.setattr(m, "_MOD", {})
    monkeypatch.setattr(pd_advection_ad, "_HELD_MOD", {})
    monkeypatch.setattr(pbl, "_YSU_HELD_AD_CACHE", {})
    monkeypatch.setattr(elementwise, "_FUSED_EW_MOD", {})
    monkeypatch.setattr(diff_lbc, "_MODS", {})
    with precision.use(real):
        rrtmgp._get_mod("rrtmgp_ad_kernels.cu")
        rrtmgp._get_mod("rrtmgp_rte_ad.cu")
        pbl._get_generated_kernel("ysu_480", "ysu_column", "tl")
        pbl._get_generated_kernel("sfclay", "sfclay_column", "ad")
        pbl._sfcdiags_fn("noah_sfcdiags_tl")
        thompson._get_module()
        dycore._get_bwd_kernel("k")
        dycore._get_jvp_kernel("k")
        diff_lbc._load_mod("diff6_lbc_ad.cu")
        acoustic_col_ad._get_mod(49)
        for m in (acoustic_simple_ad, acoustic_uv_ad, advection_ad, pd_advection_ad):
            m._get_mod()
        pd_advection_ad._get_held_mod()
        pbl._get_ysu_held_ad_kernel()
        elementwise._get_fused_ew_mod()
        les._compile("kessler", "tl", "", precision.W.ctype)
        lbc_outflow._module.cache_clear()
        lbc_outflow._module("ad")
        lbc_outflow._module.cache_clear()       # the stand-in module is not left for a later test
    families = pathlib.Path(rrtmgp.__file__).resolve().parents[1]
    sites = sum(len(re.findall(r"cp\.RawModule\(|\bload_unit\(", p.read_text(encoding="utf-8")))
                for p in families.rglob("*.py"))
    # 17 compile sites (a RawModule, or woof.ad.regional.precision.load_unit, which makes one); rrtmgp_rad's loader and the generated pbl loader each built two modules above.  A new
    # compile site is added to the calls above.
    assert (sites, len(seen)) == (17, 19), (sites, len(seen))
    for opts in seen:
        assert set(NO_CONTRACTION) <= set(opts), opts
        assert "--fmad=false" in numerics.effective_options(opts), opts
    assert "--fmad=false" not in numerics.effective_options(("--fmad=false", "-std=c++17"))


def test_a_limiter_width_on_a_case_without_the_monotonic_filter_is_named_as_inert():
    """--diff6-limiter-width on the wrf-real start (diff_6th_opt = 0) gave a gradient identical to no option,
    word for word, and said nothing; the door now names the option as having nothing to act on."""
    from types import SimpleNamespace

    from woof.ad.regional.door import inert_options
    from woof.ad.regional.options import Regularisation

    off = SimpleNamespace(diff_6th_opt=0)
    on = SimpleNamespace(diff_6th_opt=2)
    assert inert_options(Regularisation(diff6_limiter_width=2.0), off)[0].startswith(
        "--diff6-limiter-width 2 has nothing to act on")
    assert inert_options(Regularisation(diff6_limiter_width=2.0), on) == []
    assert inert_options(Regularisation(), off) == []
    assert inert_options(None, off) == []
