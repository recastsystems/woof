"""The RUC snow energy closure is opt-in, keyed, and refused where it is inert.

CPU only: the forecast test is
``tests/test_ruc_runtime.py::test_the_snow_closure_holds_a_snow_skin_at_melting_and_closes_mass``.
"""
from __future__ import annotations

import pytest

from woof.config import ConfigurationRefused, RunConfig, validate_run_config
from woof.core import ruc_tier

_BASE = dict(nx=6, ny=4, nz=20, dx=3000.0, dy=3000.0, ztop=12000.0, dt=12.0,
             run_seconds=0.0, time_step_sound=4, moist=True,
             sf_sfclay_physics=1, sf_surface_physics=3, num_soil_layers=9,
             bl_pbl_physics=1)


def test_off_by_default_and_the_default_unit_carries_no_closure_define():
    assert RunConfig.__dataclass_fields__["ruc_snow_closure"].default is False
    assert not ruc_tier.ruc_snow_closure_active()
    for snow in ("wrf_45", "wrf_461"):
        off = ruc_tier.ruc_module_defines(9, snow=snow)
        assert ("GPUWM_RUC_SNOW_CLOSURE", 1) not in off
        assert "#define GPUWM_RUC_SNOW_CLOSURE" not in \
            ruc_tier.ruc_fused_source(9, snow=snow, fast_libm=False)
        with ruc_tier.ruc_snow_closure_scope(True):
            on = ruc_tier.ruc_module_defines(9, snow=snow)
            assert on == off + (("GPUWM_RUC_SNOW_CLOSURE", 1),)
            assert ruc_tier._ruc_fused_module_key(9, snow=snow) != \
                ruc_tier._ruc_fused_module_key(9, snow=snow).replace(
                    ",GPUWM_RUC_SNOW_CLOSURE=1", "").replace(
                    "[GPUWM_RUC_SNOW_CLOSURE=1]", "")
        assert ruc_tier.ruc_module_defines(9, snow=snow) == off
    with ruc_tier.ruc_snow_closure_scope(True):
        assert ruc_tier.ruc_module_defines(6, snow="wrf_45") == (
            ("RUC_NZS", 6), ("GPUWM_RUC_SNOW_CLOSURE", 1))


def test_a_run_with_neither_arm_compiles_the_text_without_the_guards(monkeypatch):
    """Both RUC units, fused and leaf: no guard and no arm of one reaches the
    compiler, and each arm appears when it is asked for."""
    from woof.core.kernels import module_source

    closure = "Coupled finite-volume snow and soil"
    drip = "Drip is metres of water"
    for source in (ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False),
                   module_source("ruc")):
        assert "GPUWM_RUC_" not in source.replace("GPUWM_RUC_SNOW_V461", "")
        assert closure not in source and drip not in source
        assert source.count("{") == source.count("}")
    monkeypatch.setattr(ruc_tier, "canopy_drip_closed", lambda: True)
    with_drip = ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False)
    assert drip in with_drip and closure not in with_drip
    assert with_drip.count("{") == with_drip.count("}")
    with ruc_tier.ruc_snow_closure_scope(True):
        both = ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False)
    assert closure in both and both.count("{") == both.count("}")


def test_the_closure_arms_are_the_only_difference_in_the_kernels():
    """Every closure arm is inside GPUWM_RUC_SNOW_CLOSURE; nothing else moved."""
    from woof.core.kernels import _KDIR
    for name in ("ruc.cu", "ruc_fused_sfctmp.cuh"):
        text = (_KDIR / name).read_text(encoding="utf-8")
        depth = 0
        for line in text.splitlines():
            word = line.strip()
            if word.startswith(("#ifdef GPUWM_RUC_SNOW_CLOSURE",
                                "#ifndef GPUWM_RUC_SNOW_CLOSURE")):
                depth += 1
            elif word.startswith("#endif") and "GPUWM_RUC_SNOW_CLOSURE" in word:
                depth -= 1
            assert depth in (0, 1), (name, line)
        assert depth == 0, name
        assert text.count("GPUWM_RUC_SNOW_CLOSURE") > 0, name


def test_the_switch_is_refused_where_it_would_change_nothing_or_split():
    validate_run_config(RunConfig(**_BASE, ruc_snow_closure=True))
    with pytest.raises(ConfigurationRefused, match="does not run RUC"):
        validate_run_config(RunConfig(**{**_BASE, "sf_surface_physics": 2, "num_soil_layers": 4},
                                      ruc_snow_closure=True))
    with pytest.raises(ConfigurationRefused, match="spp_lsm"):
        validate_run_config(RunConfig(**_BASE, spp_lsm=1,
                                      ruc_snow_closure=True))


def test_the_canopy_drip_is_a_fast_door_default_only(monkeypatch):
    """On in a fast process that entered a WOOF-ArWen door; strict, WRF-exact, the
    adjoint's tape and a process outside the doors keep WRF's drip."""
    from woof.core import regional_speed

    define = ("GPUWM_RUC_CANOPY_DRIP", 1)
    monkeypatch.delenv(ruc_tier.CANOPY_DRIP_ENV, raising=False)
    monkeypatch.delenv(regional_speed.FAST_DEFAULTS_ENV, raising=False)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    assert define not in ruc_tier.ruc_module_defines(9)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    assert define in ruc_tier.ruc_module_defines(9)
    monkeypatch.setenv(ruc_tier.CANOPY_DRIP_ENV, "0")
    assert define not in ruc_tier.ruc_module_defines(9)
    monkeypatch.delenv(ruc_tier.CANOPY_DRIP_ENV)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert define not in ruc_tier.ruc_module_defines(9)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    assert define not in ruc_tier.ruc_module_defines(9)
    monkeypatch.setenv(ruc_tier.CANOPY_DRIP_ENV, "1")
    with pytest.raises(ValueError, match="refused under strict"):
        ruc_tier.ruc_module_defines(9)
