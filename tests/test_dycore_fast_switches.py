"""The four dycore switches: three on by default in fast numerics, one opt-in; refused where they cannot hold.

The breakages these prevent: a value-changing kernel switched on without being
asked (GPUWM_DYCORE_FAST_SLOW is not a default; the three defaults must stay off with
=0 by name and under WOOF_FAST_DEFAULTS=0, which restores the 3.0.12 default run);
a fast kernel run under strict numerics or GPUWM_WRF_EXACT=1, whose runs promise the
reference arithmetic (asked for by name it is refused; on by default it is silently
off); a fast kernel run while the regional adjoint records, whose tape has no rule for
the fast kernels; and GPUWM_FWD_SPEED=1 silently widening to parts its page does not list.
"""
import pytest

from woof.core import dycore_fast

SWITCHES = [(dycore_fast.ACOUSTIC_ENV, dycore_fast.acoustic_enabled),
            (dycore_fast.ADVECTION_ENV, dycore_fast.advection_enabled),
            (dycore_fast.DEFORMATION_ENV, dycore_fast.deformation_enabled),
            (dycore_fast.SLOW_ENV, dycore_fast.slow_enabled)]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from woof import numerics
    for env, _ in SWITCHES:
        monkeypatch.delenv(env, raising=False)
    for env in ("GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL", "WOOF_FAST_DEFAULTS", "GPUWM_WRF_EXACT",
                "GPUWM_NUMERICS"):
        monkeypatch.delenv(env, raising=False)
    # Inside one of ArWen's own doors (regional_speed.arwen_door_scope), where the defaults apply.
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    monkeypatch.setattr(numerics, "_mode", None)


DEFAULTS = SWITCHES[:3]


def test_the_defaults_are_the_three_and_slow_is_not_one():
    from woof.core import regional_speed
    assert [env for env, _ in DEFAULTS] == [e for e in regional_speed.FAST_DEFAULT_ENVS
                                            if e.startswith("GPUWM_DYCORE_FAST_")]
    assert dycore_fast.SLOW_ENV not in regional_speed.FAST_DEFAULT_ENVS


@pytest.mark.parametrize("env,enabled", DEFAULTS)
def test_on_by_default_in_fast_numerics_and_off_when_set_to_0(env, enabled, monkeypatch):
    from woof import numerics
    from woof.core import launch_observer
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    assert enabled() is True
    assert numerics._mode is None  # asking does not fix the process's numerics
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert enabled() is True
    monkeypatch.setenv(env, "0")
    assert enabled() is False
    monkeypatch.delenv(env)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    assert enabled() is False


@pytest.mark.parametrize("strict_env", [("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict")])
@pytest.mark.parametrize("env,enabled", DEFAULTS)
def test_on_by_default_is_silently_off_under_strict_numerics(env, enabled, strict_env, monkeypatch):
    monkeypatch.setenv(*strict_env)
    assert enabled() is False
    assert dycore_fast.requested(env) is False  # no fast buffers planned for a strict run


@pytest.mark.parametrize("env,enabled", DEFAULTS)
def test_on_by_default_is_silently_off_under_the_adjoint_tape(env, enabled, monkeypatch):
    from woof.core import launch_observer
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    assert enabled() is False


def test_slow_is_off_by_default_and_not_part_of_the_speed_group(monkeypatch):
    env, enabled = SWITCHES[3]
    assert enabled() is False
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert enabled() is False
    monkeypatch.setenv(env, "0")
    assert enabled() is False


@pytest.mark.parametrize("env,enabled", DEFAULTS)
def test_the_three_are_not_part_of_the_speed_group(env, enabled, monkeypatch):
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "0")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert enabled() is False


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_on_when_asked(env, enabled, monkeypatch):
    from woof import numerics
    from woof.core import launch_observer, regional_speed
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", lambda what: None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setenv(env, "1")
    assert enabled() is True


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_strict_numerics_refuses_by_name(env, enabled, monkeypatch):
    from woof import numerics
    from woof.core import regional_speed
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", lambda what: None)
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        enabled()


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_wrf_exact_refuses_by_name(env, enabled, monkeypatch):
    from woof.core import regional_speed

    def refuse(what):
        raise ValueError(f"{what} is refused under GPUWM_WRF_EXACT=1")
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", refuse)
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        enabled()


@pytest.mark.parametrize("env,enabled", SWITCHES)
def test_the_adjoint_tape_refuses_by_name(env, enabled, monkeypatch):
    from woof import numerics
    from woof.core import launch_observer, regional_speed
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.setattr(regional_speed, "refuse_under_wrf_exact", lambda what: None)
    monkeypatch.setattr(launch_observer, "OBSERVER", lambda *a, **k: None)
    monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=env):
        enabled()


def test_the_fast_units_are_composed_outside_the_shared_loader():
    """The shared loader's bytes are pinned by the strict word proofs' receipts: the switches'
    units are composed here, from the ordinary units' loader sources, and compiled with the
    ordinary route's effective options."""
    import inspect
    from woof.core import kernels
    loader = inspect.getsource(kernels)
    assert "pd_advection_fast" not in loader and "smag_deform_fast" not in loader
    assert dycore_fast.FAST_UNIT_OPTIONS == ("-std=c++17", "-ftz=true")
    pd = dycore_fast.unit_source("pd_advection_fast")
    ordinary = kernels.module_source("pd_advection")
    assert pd.startswith(dycore_fast.fast_div_source(ordinary))
    assert "void pd_apply_divlow_2d(" in pd and "void pd_fluxes_fast(" in pd
    assert "__fdiv_rn((vel * (37.0f" not in pd.split("void pd_fluxes(")[0]
    smag = dycore_fast.unit_source("smag_deform_fast")
    assert smag.startswith(kernels.module_source("smag2d"))
    assert "void wrf_smag_deform_fast(" in smag
    slow = dycore_fast.unit_source("dycore_slow_fast")
    assert slow.startswith(kernels.module_source("dycore"))
    for name in ("slow_pgf_shfl_fast", "coriolis_buoy_shfl_fast", "slow_geopotential_3d_fast",
                 "small_step_zero_pp_3d_fast", "small_step_init_3d_fast"):
        assert f"void {name}(" in slow, name
    eos = dycore_fast.unit_source("eos_fast")
    assert eos.startswith(kernels.module_source("diagnostics"))
    assert "void calc_p_alpha_3d_fast(" in eos
    assert "dycore_slow_fast" not in loader and "eos_fast" not in loader
    with pytest.raises(ValueError, match="no fast dycore unit"):
        dycore_fast.unit_source("advection")


def test_the_reciprocal_rewrite_takes_both_stencil_divisors():
    text = ("a = __fdiv_rn((vel * (37.0f * x)\n - y), 60.0f);\n"
            "b = __fdiv_rn((7.0f * x - y), 12.0f);\nc = __fdiv_rn(x, 3.0f);\n")
    out = dycore_fast.fast_div_source(text)
    assert "* 0.01666666753590107f)" in out and "* 0.0833333358168602f)" in out
    assert "__fdiv_rn(x, 3.0f)" in out and out.count("__fdiv_rn") == 1


def _stage_case(**overrides):
    import numpy as np
    from types import SimpleNamespace
    nz, ny, nx = overrides.pop("shape", (10, 33, 47))
    cfg = SimpleNamespace(nested=False, h_sca_adv_order=5, v_sca_adv_order=3, dx=3000.0,
                          dy=3000.0)
    for name in ("nested", "h_sca_adv_order", "v_sca_adv_order"):
        if name in overrides:
            setattr(cfg, name, overrides.pop(name))
    state = SimpleNamespace(msft=np.ones((ny, nx), np.float32), has_msf=True,
                            scratch=lambda shape, slot: np.zeros(shape, np.float32))
    q = np.zeros((nz, ny, nx), np.float32)
    kwargs = dict(final=False, implicit=None, held=None, recompute=False, boundary=True,
                  export=False, physics_tendencies=None, fixed_tendencies=None)
    name = overrides.pop("name", "qr")
    kwargs.update(overrides)
    return state, cfg, name, q, kwargs


@pytest.mark.parametrize("overrides", [
    {"final": True}, {"implicit": object()}, {"name": "qv"}, {"held": object()},
    {"recompute": True}, {"nested": True}, {"boundary": False}, {"export": True},
    {"h_sca_adv_order": 3}, {"v_sca_adv_order": 7}, {"shape": (10, 6, 47)},
    {"shape": (10, 33, 6)},
], ids=lambda o: next(iter(o)))
def test_the_fused_stage_update_keeps_out_of_every_case_it_cannot_hold(overrides, monkeypatch):
    """moist._fast_scalar_stage runs only for a species with no lateral tendency of its own, on
    a specified-boundary domain at fifth order, outside the clamped final stage, without IEVA,
    not qv, not nested, not exporting forcing, at a vertical order the kernel has, and on a
    domain at least as wide as the fifth-order stencil.  The breakage this prevents: the fused
    update taking a stage whose tendency another reader needs, or a stencil wider than the
    domain."""
    from woof.core import advection, moist
    launched = []
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: True)
    monkeypatch.setattr(advection, "launch_flux_div_scalar_shfl",
                        lambda *a, **k: launched.append(k))
    state, cfg, name, q, kwargs = _stage_case(**dict(overrides))
    assert moist._fast_scalar_stage(state, cfg, name, q, q, None, None, None, None, None, 6.0,
                                    **kwargs) is False
    assert launched == []


def test_the_fused_stage_update_runs_where_it_holds(monkeypatch):
    from woof.core import advection, moist
    launched = []
    monkeypatch.setattr(advection, "launch_flux_div_scalar_shfl",
                        lambda *a, **k: launched.append(k))
    state, cfg, name, q, kwargs = _stage_case()
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: False)
    assert moist._fast_scalar_stage(state, cfg, name, q, q, None, None, None, None, None, 6.0,
                                    **kwargs) is False
    monkeypatch.setattr(dycore_fast, "advection_enabled", lambda: True)
    assert moist._fast_scalar_stage(state, cfg, name, q, q, None, None, None, None, None, 6.0,
                                    **kwargs) is True
    assert len(launched) == 1 and launched[0]["mode"] == 1


def test_the_page_names_every_switch():
    from pathlib import Path
    page = (Path(__file__).resolve().parents[1] / "docs" / "regional-fast.md").read_text(encoding="utf-8")
    for env, _ in SWITCHES:
        assert f"`{env}=1`" in page


def _slow_cfg(**kw):
    from types import SimpleNamespace
    base = dict(use_theta_m=0, h_sca_adv_order=5, v_sca_adv_order=3, h_mom_adv_order=5,
                open_x=False, open_y=False, specified=True, nested=False, zadvect_implicit=0)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("cfg_kw,has_msf", [
    ({"use_theta_m": 1}, True), ({"h_sca_adv_order": 3}, True), ({"h_mom_adv_order": 3}, True),
    ({"open_x": True, "specified": False}, True), ({}, False),
], ids=["theta_m", "h_sca_3", "h_mom_3", "open_radiative", "no_msf"])
def test_the_fused_slow_forcing_keeps_out_of_every_case_it_cannot_hold(cfg_kw, has_msf):
    """GPUWM_DYCORE_FAST_SLOW's fused large-step forcing covers map-factor domains at fifth order with dry
    potential temperature and periodic or specified boundaries.  The breakage this prevents: the fused kernels
    (which carry no moist-theta, lower-order or radiative-boundary arm) taking a domain they would solve wrongly."""
    from types import SimpleNamespace
    from woof.core import dycore  # noqa: F401  (the launchers read their only caller from sys.modules)
    state = SimpleNamespace(has_msf=has_msf)
    assert dycore_fast.slow_applies(state, _slow_cfg(**cfg_kw)) is False
    assert dycore_fast.slow_applies(SimpleNamespace(has_msf=True), _slow_cfg()) is True
    assert dycore_fast.slow_applies(SimpleNamespace(has_msf=True),
                                    _slow_cfg(specified=False)) is True


def test_the_w_loading_reads_cqw_only_where_cq_sums_the_same_species():
    """The fused buoyancy reads the stage's cqw only for the Thompson schemes, whose cq sums exactly the six
    masses the ordinary buoyancy loads; every other scheme reads its species in the ordinary moist mode.  The
    breakage this prevents: a scheme whose cq counts other species (Kessler's three, hail, registered slots)
    loading w with the wrong water."""
    import numpy as np
    from types import SimpleNamespace
    q = np.zeros((2, 3, 4), np.float32)
    six = dict(qv=q, qc=q, qr=q, qi=q, qs=q, qg=q, qh=None, p=q)
    assert dycore_fast._buoyancy_species(SimpleNamespace(**six), SimpleNamespace(mp_physics=8), True)[0] == -1
    assert dycore_fast._buoyancy_species(SimpleNamespace(**six), SimpleNamespace(mp_physics=28), True)[0] == -1
    assert dycore_fast._buoyancy_species(SimpleNamespace(**six), SimpleNamespace(mp_physics=8), False)[0] == 2
    assert dycore_fast._buoyancy_species(SimpleNamespace(**six), SimpleNamespace(mp_physics=6), True)[0] == 2
    hail = dict(six, qh=q)
    assert dycore_fast._buoyancy_species(SimpleNamespace(**hail), SimpleNamespace(mp_physics=8), True)[0] == 3
    kessler = dict(qv=q, qc=q, qr=q, qi=None, qs=None, qg=None, qh=None, p=q)
    assert dycore_fast._buoyancy_species(SimpleNamespace(**kessler), SimpleNamespace(mp_physics=1), True)[0] == 1
    dry = dict(qv=None, p=q)
    assert dycore_fast._buoyancy_species(SimpleNamespace(**dry), SimpleNamespace(mp_physics=0), False)[0] == 0
