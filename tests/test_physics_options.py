"""The experimental physics options: defaults, refusals and identity (CPU).

``pbl3d_opt`` (woof.core.pbl3d), ``cloud_shadow_3d`` (woof.core.cloud_shadow3d)
and ``p3_wet_ice_refl`` (woof.core.p3_wet_ice).  The kernels' own tests are in
tests/test_physics_options_gpu.py.
"""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from woof.config import ConfigurationRefused, RunConfig, validate_run_config

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ("pbl3d_opt", "cloud_shadow_3d", "p3_wet_ice_refl")
BASE = dict(nx=12, ny=12, nz=20, dx=3000.0, dy=3000.0, dt=15.0, ztop=16000.0,
            run_seconds=60.0, moist=True, num_soil_layers=9)
MYNN = dict(BASE, mp_physics=8, bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3, km_opt=4)
SUN = dict(MYNN, ra_lw_physics=4, ra_sw_physics=4, radt=10.0)
P3 = dict(MYNN, mp_physics=50)


def _validated(**keys):
    return validate_run_config(RunConfig(**keys))


def test_every_option_is_off_and_keyword_only_by_default():
    for name in OPTIONS:
        field = RunConfig.__dataclass_fields__[name]
        assert field.default == 0 and field.kw_only, name


@pytest.mark.parametrize("keys, option", [
    (MYNN, "pbl3d_opt"), (SUN, "cloud_shadow_3d"), (P3, "p3_wet_ice_refl")])
def test_each_option_is_admitted_where_it_acts(keys, option):
    assert getattr(_validated(**keys, **{option: 1}), option) == 1


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("value", [2, -1, True, 1.0, "1"])
def test_only_zero_and_one_are_values(option, value):
    keys = dict(SUN, mp_physics=50, **{option: value})
    with pytest.raises((ConfigurationRefused, TypeError, ValueError), match=option):
        _validated(**keys)


@pytest.mark.parametrize("changes, words", [
    (dict(bl_pbl_physics=1), "bl_pbl_physics=5"),
    (dict(sf_sfclay_physics=1, bl_pbl_physics=1), "sf_sfclay_physics=5"),
    # km_opt = 1 runs with MYNN on its own, so only the option's refusal stops it.
    (dict(km_opt=1), "pbl3d_opt=1 needs km_opt=4"),
    (dict(mynn_sfclay_variant="mynnsfc_b66187f"), "mynnsfc_b66187f"),
])
def test_pbl3d_refuses_what_it_cannot_act_on(changes, words):
    with pytest.raises((ConfigurationRefused, ValueError, NotImplementedError), match=words):
        _validated(**dict(MYNN, **changes), pbl3d_opt=1)


@pytest.mark.parametrize("changes, words", [
    (dict(ra_sw_physics=1, ra_lw_physics=1), "ra_sw_physics=4"),
    (dict(swint_opt=2), "FARMS"),
])
def test_cloud_shadow_refuses_what_it_cannot_act_on(changes, words):
    with pytest.raises((ConfigurationRefused, ValueError), match=words):
        _validated(**dict(SUN, **changes), cloud_shadow_3d=1)


@pytest.mark.parametrize("changes, words", [
    (dict(mp_physics=8), "requires mp_physics=50"),
    (dict(mp_physics=52), "two-category"),
    (dict(p3_backend="reference"), "reference"),
])
def test_wet_ice_refuses_what_it_cannot_read(changes, words):
    with pytest.raises((ConfigurationRefused, ValueError), match=words):
        _validated(**dict(P3, **changes), p3_wet_ice_refl=1)


def test_off_is_absent_from_the_restart_identity():
    from woof.checkpoint_identity import drop_capability_campaign_keys
    values = dataclasses.asdict(RunConfig(**SUN))
    drop_capability_campaign_keys(values)
    assert not set(OPTIONS) & set(values)
    values = dataclasses.asdict(RunConfig(**SUN, pbl3d_opt=1, cloud_shadow_3d=1))
    drop_capability_campaign_keys(values)
    assert values["pbl3d_opt"] == values["cloud_shadow_3d"] == 1
    assert "p3_wet_ice_refl" not in values


def test_split_domains_refuse_the_cloud_shadow_ray():
    from woof.core.devices import DevicesRefused, validate_ranked_physics
    validate_ranked_physics(RunConfig(**SUN))
    with pytest.raises(DevicesRefused, match="cloud_shadow_3d"):
        validate_ranked_physics(RunConfig(**SUN, cloud_shadow_3d=1))


def test_a_split_domain_runs_the_3d_turbulence_terms():
    """QKE crosses the seam every step and the terms reach one column: a split run takes pbl3d_opt = 1."""
    from woof.core.devices import validate_ranked_physics
    validate_ranked_physics(RunConfig(**MYNN, pbl3d_opt=1))


def test_a_nest_may_run_the_two_grid_scale_options_alone():
    from woof.experiment import _DOMAIN_RUN_OVERRIDES as keys
    assert {"pbl3d_opt", "cloud_shadow_3d"} <= set(keys)


def test_the_scratch_registry_prices_exactly_what_each_option_draws():
    from woof.core import preflight
    from woof.core.cloud_shadow3d import scratch_shapes
    slots = lambda cfg: preflight.scratch_slot_registry(cfg)
    for keys, option, added in (
            (MYNN, "pbl3d_opt", {"pbl3d_qke"}),
            (SUN, "cloud_shadow_3d", {f"cs3d_{n}" for n in scratch_shapes(20, 12, 12)}),
            (P3, "p3_wet_ice_refl", {"p3_zwet", "p3_fw"})):
        off, on = slots(RunConfig(**keys)), slots(RunConfig(**keys, **{option: 1}))
        assert set(on) - set(off) == added and not set(off) - set(on)


def test_every_work_array_is_classified_for_the_checkpoint():
    """The first real run of each option ended at its final state digest without this."""
    from woof.core.cloud_shadow3d import scratch_shapes
    from woof.io.restart import classify_scratch_slot
    for name in ["pbl3d_qke", "p3_zwet", "p3_fw"] + [f"cs3d_{n}" for n in scratch_shapes(20, 12, 12)]:
        assert classify_scratch_slot(name) == "rebuild", name


def test_the_guide_names_every_option_and_its_switch():
    text = (ROOT / "docs" / "physics-options.md").read_text(encoding="utf-8")
    for name in OPTIONS:
        assert re.search(rf"`{name} = 1`", text), name


def test_the_regional_adjoint_refuses_a_run_with_the_shadow_on():
    import types
    from woof.ad.regional.suite import RefusedOption, SUITE, check_config
    words = {option: allowed[0] for option, (allowed, _) in SUITE.items()}
    cfg = types.SimpleNamespace(**words, ra_physics=0, open_x=False, open_y=False, cloud_shadow_3d=1)
    with pytest.raises(RefusedOption, match="cloud_shadow_3d=1"):
        check_config(cfg)
    cfg.cloud_shadow_3d = 0
    check_config(cfg)
