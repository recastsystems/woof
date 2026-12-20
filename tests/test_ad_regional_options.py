"""The regional adjoint's derivative-only options are off by default and refuse bad values by name.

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
    assert not r.active
    assert options.current() == r


@pytest.mark.parametrize("kw", [{"diff6_limiter_width": -1.0}, {"diff6_limiter_width": float("nan")},
                                {"diff6_limiter_width": float("inf")}, {"cloud_fraction": "frozen"}])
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
    families = pathlib.Path(rrtmgp.__file__).resolve().parents[1]
    sites = sum(len(re.findall(r"cp\.RawModule\(|\bload_unit\(", p.read_text(encoding="utf-8")))
                for p in families.rglob("*.py"))
    # 16 compile sites (a RawModule, or woof.ad.regional.precision.load_unit, which makes one); rrtmgp_rad's loader and the generated pbl loader each built two modules above.  A new
    # compile site is added to the calls above.
    assert (sites, len(seen)) == (16, 18), (sites, len(seen))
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
