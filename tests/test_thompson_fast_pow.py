"""WOOF_THOMPSON_FAST_POW (algebraic powers in classic Thompson; on by default in fast numerics
since 3.0.13, off with =0 or WOOF_FAST_DEFAULTS=0).

THE BREAKAGE THIS PREVENTS
--------------------------
* A restored forecast (WOOF_FAST_DEFAULTS=0, or the switch =0) taking the rewritten unit: its
  classic adapter's launches must come from the ordinary ``thompson`` unit, whose source must
  not change.
* A strict, WRF-exact or adjoint run getting the rewritten powers: on by default the switch reads
  False there, and asked for by name it must raise by name.
* ``GPUWM_FWD_SPEED=1`` users silently getting new microphysics values on upgrade.
* A Thompson source edit leaving the rewrite partial: every rewritten call must be found exactly
  as many times as the rewrite expects, and a miss must raise.
* The two Thompson switches together quietly dropping one of them: with both on, the launches
  must come from the binary32 unit of the rewritten source.
"""
from __future__ import annotations

import re

import pytest

from woof.core import kernels as kernel_loader
from woof.core import thompson_fast_pow as tfp


def _clear(monkeypatch, mode="fast"):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for var in (tfp.ENV, "WOOF_THOMPSON_F32", "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL",
                "WOOF_FAST_DEFAULTS", "GPUWM_WRF_EXACT", "GPUWM_NUMERICS"):
        monkeypatch.delenv(var, raising=False)
    # Inside one of ArWen's own doors (regional_speed.arwen_door_scope), where the defaults apply.
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    if mode is not None:
        monkeypatch.setenv("GPUWM_NUMERICS", mode)


def test_on_by_default_without_freezing_the_numerics_mode(monkeypatch):
    from woof import numerics
    _clear(monkeypatch, mode=None)
    assert tfp.enabled() is True
    assert numerics._mode is None
    monkeypatch.setenv(tfp.ENV, "0")
    assert tfp.enabled() is False
    monkeypatch.delenv(tfp.ENV)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    assert tfp.enabled() is False
    assert numerics._mode is None
    ordinary = kernel_loader.module_source("thompson")
    assert "_th_pow3" not in ordinary and "cbrtf(lambda_arg)" not in ordinary


@pytest.mark.parametrize("how", ["strict", "wrf_exact", "adjoint"])
def test_on_by_default_is_silently_off_under_strict_numerics_and_the_adjoint(monkeypatch, how):
    from woof.core import launch_observer
    _clear(monkeypatch, mode="strict" if how == "strict" else None)
    if how == "wrf_exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    if how == "adjoint":
        monkeypatch.setattr(launch_observer, "OBSERVER", object())
    assert tfp.enabled() is False


def test_fwd_speed_does_not_turn_it_on(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert tfp.enabled() is False


@pytest.mark.parametrize("how", ["strict", "wrf_exact"])
def test_refused_by_name_under_strict_numerics(monkeypatch, how):
    _clear(monkeypatch, mode="strict" if how == "strict" else None)
    if how == "wrf_exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv(tfp.ENV, "1")
    with pytest.raises(ValueError, match="WOOF_THOMPSON_FAST_POW=1 is refused under strict numerics"):
        tfp.enabled()


def test_refused_while_a_launch_observer_is_attached(monkeypatch):
    from woof.core import launch_observer
    _clear(monkeypatch)
    monkeypatch.setenv(tfp.ENV, "1")
    monkeypatch.setattr(launch_observer, "OBSERVER", object())
    with pytest.raises(ValueError, match="no adjoint"):
        tfp.enabled()


def test_the_unit_is_the_ordinary_unit_rewritten_at_every_site():
    ordinary = kernel_loader.module_source("thompson")
    unit = tfp.unit_source(tfp.UNIT)
    assert unit == tfp.rewrite_source(ordinary)
    for old, new, sites in tfp.REWRITES:
        assert old not in unit
        assert unit.count(new) >= sites
    assert unit.count("cbrtf(lambda_arg)") == 14
    # The rewrite leaves every other pow call as it was.
    left = len(re.findall(r"\bpow\(", ordinary)) - 2 * 2 - 2 * 2 - 11 - 2 - 2
    assert len(re.findall(r"\bpow\(", unit)) == left
    with pytest.raises(RuntimeError, match="expected 11"):
        tfp.rewrite_source(ordinary.replace("pow(lambda, 3.0)", "pow(lambda,3.0)", 1))


def test_both_switches_compose_binary32_after_the_rewrite():
    from woof.core import thompson_f32
    both = tfp.unit_source(tfp.F32_UNIT)
    assert both == thompson_f32.rewrite_source(tfp.rewrite_source(kernel_loader.module_source("thompson")))
    assert re.search(r"\bdouble\b", both) is None
    assert "float _th_pow3(float x)" in both


def test_router_takes_the_unit_each_switch_names(monkeypatch):
    from woof.core import thompson, thompson_f32
    _clear(monkeypatch)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")  # by name here; the default is held below
    monkeypatch.setattr(thompson, "get_kernel", thompson.get_kernel)     # restored after the test
    seen = []
    monkeypatch.setattr(tfp, "get_kernel",
                        lambda func, unit=tfp.UNIT: seen.append(unit) or (unit, func))
    monkeypatch.setattr(thompson_f32, "get_kernel", lambda func: seen.append("thompson_f32") or ("thompson_f32", func))
    monkeypatch.setenv(tfp.ENV, "1")
    thompson_f32.install_launch_router()
    router = thompson.get_kernel
    assert router("thompson", "thompson_adapter_entry") == ("thompson_fast_pow", "thompson_adapter_entry")
    monkeypatch.setenv("WOOF_THOMPSON_F32", "1")
    launch = router("thompson", "thompson_adapter_entry")
    assert isinstance(launch, thompson_f32._Binary32Launch)
    monkeypatch.delenv(tfp.ENV)
    assert router("thompson", "thompson_adapter_entry") == ("thompson_f32", "thompson_adapter_entry")
    monkeypatch.delenv("WOOF_THOMPSON_F32")
    assert seen == ["thompson_fast_pow", "thompson_f32_fast_pow", "thompson_f32"]
    # Both off: the ordinary loader the router wraps.
    assert router._ordinary is not None
    # On by default inside ArWen's doors: the binary32 unit of the rewritten source, neither switch set.
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    assert isinstance(router("thompson", "thompson_adapter_entry"), thompson_f32._Binary32Launch)
    assert seen[-1] == "thompson_f32_fast_pow"
    monkeypatch.setenv("WOOF_THOMPSON_F32", "0")
    assert router("thompson", "thompson_adapter_entry") == ("thompson_fast_pow", "thompson_adapter_entry")


def test_the_units_are_composed_outside_the_shared_loader():
    """The shared loader's bytes are pinned and sealed by the strict word proofs' receipts; the
    opt-in's units are composed and compiled in its own module, with the ordinary unit's
    effective options, so the switch moves no seal."""
    import inspect
    from woof.core import kernels
    loader = inspect.getsource(kernels)
    assert "thompson_fast_pow" not in loader and "fast_pow" not in loader
    assert tfp.OPTIONS == ("-std=c++17", "-ftz=true")
    with pytest.raises(ValueError, match="no unit"):
        tfp.unit_source("thompson")
