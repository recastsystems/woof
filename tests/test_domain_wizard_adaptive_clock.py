"""`woof domain --clock`: the adaptive clock through the existing config keys.

The wizard writes ``use_adaptive_time_step``, and at 4 km or finer the
storm-scale step's ceiling, targets and implicit vertical advection.
Coarser domains keep WRF's own per-spacing bounds, every domain its
configured first step, and the terrain clock's launch-time ceiling still
lands on the domains that need it.  ``auto`` picks adaptive only where both tables cover the
grid; ``adaptive`` on a grid its bounds cannot hold is refused by name.
"""

import argparse
from datetime import datetime
from fractions import Fraction

import pytest

from woof import domain_wizard as wizard
from woof.domain_wizard import experiment_from_text


def render(*, lat=35.3, dx=3000., ratios=(), clock=None, source="gfs"):
    kwargs = {} if clock is None else {"clock": clock}
    return wizard.render_config(
        name="clock", start_time=datetime(2026, 9, 5), hours=6,
        projection=wizard._projection_entries(lat, -97.5, "auto"),
        dims=[(64, 64)] + [(48, 48)] * len(ratios), ratios=ratios,
        fetch_hints=wizard._candidate_fetch_hints(source), case_data=None,
        root_dx_m=dx, **kwargs)


def first_step(domain):
    return Fraction(domain.time_step) + Fraction(
        domain.time_step_fract_num, domain.time_step_fract_den)


STEP = ("max_time_step", "target_cfl", "target_hcfl")


@pytest.mark.parametrize("dx, ratios, steps", [
    (3000., (), [(36, 2.5, 1.1)]),
    (1000., (), [(12, 2.5, 1.1)]),
    # The loader hands a nest its parent's ceiling over the step ratio.
    (3000., (3,), [(36, 2.5, 1.1), (12, 2.5, 1.1)]),
    # A coarse root keeps WRF's bounds; its storm-scale nest carries its own.
    (12000., (4,), [(-1, 1.2, 0.84), (36, 2.5, 1.1)]),
    (12000., (4, 3), [(-1, 1.2, 0.84), (36, 2.5, 1.1), (12, 2.5, 1.1)]),
])
def test_a_storm_scale_grid_may_step_12_s_per_km(dx, ratios, steps):
    """Before: 24 s at 3 km, and near 18 s in a storm (1549 steps over 8 h of the Ohio storm day of
    16 May 2025; 841 with these settings)."""
    text = render(dx=dx, ratios=ratios, clock="adaptive")
    exp = experiment_from_text(text, source="<adaptive>")
    assert [tuple(getattr(dc.run, key) for key in STEP) for dc in exp.domains] == steps
    assert all((dc.run.zadvect_implicit, dc.run.w_crit_cfl) == (1, 2.2) for dc in exp.domains)
    assert all(dc.run.max_step_increase_pct == 5 for dc in exp.domains)
    assert "# LONG STEP: the step may grow to " in text


def test_a_coarse_grid_and_the_fixed_clock_carry_no_storm_scale_step():
    for text in (render(dx=9000., clock="adaptive"), render(clock="fixed"), render(ratios=(3,), clock="fixed")):
        assert not any(word in text for word in (*STEP, "zadvect_implicit", "LONG STEP"))


def test_the_storm_scale_step_leaves_what_the_file_states():
    from woof.core.adaptive_clock import with_storm_scale_step

    shared = {"use_adaptive_time_step": True, "max_time_step": 20, "w_crit_cfl": 2.0}
    assert "36 s at 3 km" in with_storm_scale_step(shared, [{}], root_dx_m=3000.0)
    assert (shared["max_time_step"], shared["w_crit_cfl"], shared["target_cfl"]) == (20, 2.0, 2.5)
    assert with_storm_scale_step({}, [{}], root_dx_m=3000.0) is None


def test_adaptive_writes_the_one_key_and_keeps_every_bound_per_domain():
    fixed = experiment_from_text(render(dx=12000., ratios=(2,)), source="<fixed>")
    text = render(dx=12000., ratios=(2,), clock="adaptive")
    exp = experiment_from_text(text, source="<adaptive>")
    assert "use_adaptive_time_step = true" in text
    assert "# CLOCK: adaptive." in text
    assert all(dc.run.use_adaptive_time_step for dc in exp.domains)
    assert exp.root.run.step_to_output_time is True
    # No clamp is written, in [shared] or per domain: each keeps WRF's
    # -1 fill-in for its own spacing and its configured first step.
    for dc in exp.domains:
        for key in ("starting_time_step", "max_time_step", "min_time_step"):
            assert getattr(dc.run, key) == -1, (dc.grid_id, key)
    assert first_step(exp.root) == first_step(fixed.root) == 60
    assert [dc.run.dt for dc in exp.domains] == [dc.run.dt for dc in fixed.domains]


def test_the_library_default_and_fixed_keep_the_fixed_bytes():
    assert render() == render(clock="fixed")
    assert "use_adaptive_time_step" not in render()
    assert "CLOCK:" not in render(clock="fixed")


@pytest.mark.parametrize('lat,dx,ratios,adaptive', [
    pytest.param(35.3, 3000., (), True, id='35.3-3000.0-ratios0-True'),
    pytest.param(35.3, 12000., (4,), True, id='35.3-12000.0-ratios1-True'),
    pytest.param(35.3, 48000., (), False, id='35.3-48000.0-ratios5-False'),
    pytest.param(14., 3000., (), True, id='14.0-3000.0-ratios6-True'),
])
def test_auto_is_adaptive_only_where_both_tables_cover_the_grid(lat, dx, ratios, adaptive):
    text = render(lat=lat, dx=dx, ratios=ratios, clock="auto")
    exp = experiment_from_text(text, source="<auto>")
    assert exp.root.run.use_adaptive_time_step is adaptive
    chosen, why = wizard.clock_decision(
        "auto", time_step=first_step(exp.root), root_dx_m=dx, ratios=ratios)
    assert chosen is adaptive
    assert why.startswith("auto chose adaptive" if adaptive else "auto kept the fixed step")


def test_adaptive_is_refused_on_a_step_under_its_floor_naming_the_grid():
    with pytest.raises(ValueError) as refused:
        wizard.clock_decision("adaptive", time_step=Fraction(15, 2),
                              root_dx_m=3000., ratios=())
    message = str(refused.value)
    assert "d01 at 3000 m starts at 7.5 s" in message
    assert "9..24 s" in message and "--clock fixed" in message


def test_adaptive_is_refused_where_the_floor_rounds_to_zero():
    with pytest.raises(ValueError, match=r"d01 at 100 m .* outside the 0\.\.1 s"):
        render(dx=100., clock="adaptive")


@pytest.mark.parametrize("slope, crest, wind, longest", [
    (0.42, 3584., 45., 24.),    # Washington's Cascades, 10 Dec 2025 14 UTC: unstable within the hour at 36 s, clean at 24 s
    (0.16, 1598., 48., 24.),    # 15 March 2025 18 UTC: the measured clock alone gives 15 s, 1,440 steps in 6 h where 24 s took 914
    (0.05, 1098., 33., 33.)])   # Iowa, 21 May 2024 18 UTC
@pytest.mark.parametrize("dx, ratios", [(3000., ()), (12000., (4,))])
def test_a_new_file_from_hrrr_steps_what_its_ground_holds_and_never_under_wrfs_bound(dx, ratios, slope, crest, wind, longest):
    """NOAA's settings for an HRRR start pin the clock for WRF's 8 s per km, and the pin stands beside the longer step."""
    from woof.terrain_clock import CrestWind, _adaptive_upper, adapt_experiment_clock
    exp = experiment_from_text(render(source="hrrr", dx=dx, ratios=ratios, clock="adaptive"), source="<adaptive>")
    grid = next(dc for dc in exp.domains if dc.run.dx <= 4000.)
    said = []
    adapted, (row,) = adapt_experiment_clock(
        exp, {grid.grid_id: slope}, {grid.grid_id: CrestWind("d", crest, wind, "start", "d", crest)},
        announce=said.append, caution=said.append)
    run = next(dc.run for dc in adapted.domains if dc.grid_id == grid.grid_id)
    assert row.pinned and row.division == 1 and float(_adaptive_upper(run)) == longest
    assert f"and {longest:g} s on" in said[0]
    assert (run.target_cfl, run.target_hcfl) == (2.5, 1.1)
    # the same start on the bounds 3.0.19 wrote keeps every field
    from dataclasses import replace
    from woof.terrain_clock import derive_clock
    old = derive_clock(grid.grid_id, replace(grid.run, max_time_step=24), exp.dt_exact(grid.grid_id), slope,
                       CrestWind("d", crest, wind, "start", "d", crest))
    assert old.pinned and not old.adapted


@pytest.mark.parametrize("dx, ratios", [(3000., ()), (12000., (4,))])
def test_a_new_file_from_another_source_has_the_measured_cap(dx, ratios):
    exp = experiment_from_text(render(source="gfs", dx=dx, ratios=ratios, clock="adaptive"), source="<adaptive>")
    assert [dc.run.terrain_clock for dc in exp.domains if dc.run.dx <= 4000.] == ["local_face"]


@pytest.mark.parametrize("source, jet, longest", [
    ("hrrr", 100., 33.), ("gfs", 100., 33.),   # Iowa, 21 May 2024 18 UTC: the ground's own cap stands
    ("hrrr", 125., 30.), ("gfs", 125., 30.)])  # the jet of 13 Jan 2024 18 UTC: 33 s gave noise at jet level, 30 s none
def test_the_longer_step_keeps_to_what_the_jet_holds(source, jet, longest):
    """The breakage: the clock read u and v each by itself, and a jet across the grid is unstable by their sum."""
    from woof.terrain_clock import CrestWind, _adaptive_upper, adapt_experiment_clock
    exp = experiment_from_text(render(source=source, clock="adaptive"), source="<adaptive>")
    crest = CrestWind("d", 1098., 33., "start", "d", 1098., jet)
    adapted, (row,) = adapt_experiment_clock(exp, {1: 0.05}, {1: crest})
    assert float(_adaptive_upper(adapted.root.run)) == longest
    assert (row.receipt()["max_time_step_from"] == "jet") == (longest == 30.)
    said = row.pinned_sentence() if row.pinned else row.sentence()
    assert ("the wind aloft, |u| + |v| up to 125 m/s, holds a longest step of 30 s" in said) == (longest == 30.)


def test_the_jet_is_read_from_the_whole_column_and_for_the_longer_step_only():
    import numpy as np
    from dataclasses import replace
    from woof.terrain_clock import StartWinds, tree_crest_winds
    exp = experiment_from_text(render(source="hrrr", clock="adaptive"), source="<adaptive>")
    u, v = np.full((3, 4, 6), 10.), np.full((3, 5, 5), 5.)
    u[2, 1, 2], v[2, 1, 2] = -70., 55.
    phb = np.broadcast_to(np.array([0., 5e3, 5e4, 1e5])[:, None, None], (4, 4, 5))
    start = StartWinds.from_fields("d01", u, v, np.zeros_like(phb), phb)
    wind = tree_crest_winds(exp, {1: 100.}, {1: [start]})[1]
    assert wind.jet_m_s == 125. and wind.wind_m_s < 12.
    root = exp.domains[0]
    old = replace(exp, domains=(replace(root, run=replace(root.run, max_time_step=24)),))
    assert tree_crest_winds(old, {1: 100.}, {1: [start]})[1].jet_m_s is None


def test_an_hrrr_start_on_the_fixed_clock_keeps_noaas_pin():
    assert experiment_from_text(render(source="hrrr", clock="fixed"), source="<fixed>").root.run.terrain_clock == "pinned"


def test_the_terrain_clock_still_caps_a_wizard_adaptive_domain():
    from woof.terrain_clock import CrestWind, derive_clock, retime_experiment

    exp = experiment_from_text(render(clock="adaptive"), source="<adaptive>")
    crest = CrestWind(label="d01", crest_height_m=4500., wind_m_s=50.,
                      when="start", source="d01", height_m=4600.)
    clock = derive_clock(1, exp.root.run, exp.dt_exact(1), 0.41, crest)
    # WRF's fill-in ceiling at 3 km is 24 s; steep ground under a strong
    # crest-level wind holds less, and the rule writes that as the cap.
    assert clock.ceiling is not None and clock.ceiling < 24
    retimed, _ = retime_experiment(exp, {1: clock.division},
                                   {1: clock.time_step_sound},
                                   {1: clock.ceiling})
    assert Fraction(retimed.root.run.max_time_step,
                    retimed.root.run.max_time_step_den or 1) == clock.ceiling
    assert retimed.root.run.use_adaptive_time_step


def _door(tmp_path, *extra, explain=False):
    parser = argparse.ArgumentParser()
    wizard.register_cli(parser.add_subparsers())
    out = tmp_path / "forecast.toml"
    argv = ["domain", "--source", "gfs", "--cycle", "2026-09-05T00",
            "--hours", "6", "--root-dx", "3", "--point", "35.3,-97.5",
            "--point-extent-km", "300", "--vram-gib", "16", "--tiles", "off",
            "--out", str(out), *extra]
    args = parser.parse_args(argv)
    # --explain belongs to the top-level parser; the door reads it off args.
    args.explain = explain
    assert wizard.domain_main(args) == 0
    return experiment_from_text(out.read_text(), source=str(out))


@pytest.mark.parametrize('flag,adaptive', [
    pytest.param((), True, id='flag0-True'),
])
def test_the_door_writes_the_clock_it_was_asked_for(tmp_path, capsys, flag, adaptive):
    exp = _door(tmp_path, *flag)
    assert exp.root.run.use_adaptive_time_step is adaptive
    headline = next(line for line in capsys.readouterr().out.splitlines()
                    if line.startswith("woof domain: '"))
    assert headline.endswith(", adaptive time step") is adaptive


def test_explain_says_why_the_clock_was_chosen(tmp_path, capsys):
    _door(tmp_path, "--clock", "auto", explain=True)
    said = capsys.readouterr().out
    assert ("domain: adaptive time step (auto chose adaptive: every grid "
            "starts inside the adaptive clock's bounds") in said


def test_a_run_plan_intent_carries_the_clock_to_the_door(tmp_path):
    from woof.runplan import _INTENT_DELIVERY, intent_arguments

    assert _INTENT_DELIVERY["clock"] == "config"
    argv = intent_arguments({"clock": "fixed", "source": "gfs"}, out=tmp_path / "x.toml")
    assert argv[argv.index("--clock") + 1] == "fixed"


def _drafts():
    from woof.gui.api import CreateMixin

    class Drafts(CreateMixin):
        def _offered(self):
            return {"sources": [{"id": "gfs", "route": "prepared"}]}

        def availability_of(self, *args, **kwargs):
            return {"starts": "yes"}

    return Drafts()


def _payload(**extra):
    return {"name": "clock-run", "source": "gfs", "cycle": "2026-09-24T00",
            "card": "8gb", "lat": 35, "lon": -100, **extra}


def test_new_forecast_passes_its_clock_choice_into_the_plan(tmp_path):
    from woof.gui.api import CreateMixin

    draft = _drafts().draft(_payload(clock="adaptive"), need_name=True)
    intent = CreateMixin.plan_document(draft, tmp_path)["config"]["intent"]
    assert intent["clock"] == "adaptive"
    left = _drafts().draft(_payload(), need_name=True)
    assert "clock" not in CreateMixin.plan_document(left, tmp_path)["config"]["intent"]


def test_new_forecast_refuses_a_clock_the_door_does_not_take():
    from woof.gui.api import ApiError

    with pytest.raises(ApiError, match="adaptive or fixed"):
        _drafts().draft(_payload(clock="sometimes"), need_name=True)


def test_the_storm_following_route_refuses_a_clock_choice_by_name():
    # The cyclone setup writes its own configuration, clock included, so
    # a choice beside it would be written into the plan and never run.
    from woof.gui.api import ApiError

    with pytest.raises(ApiError) as refused:
        _drafts().draft(_payload(clock="adaptive", following=True), need_name=True)
    assert "a time step choice would not be used" in str(refused.value)


@pytest.mark.parametrize("ratios", [(4,), (4, 3)])
def test_an_adaptive_nested_tree_takes_the_nest_lattice(ratios):
    """THE BREAKAGE (3.0.19): ``adaptive_nest_lattice`` (the outer step with the fewest nested cell-steps, 6%
    faster on a three-domain 250 m tree) was off unless typed and named nowhere a user would look, so no
    wizard-made nested run took it."""
    text = render(dx=12000., ratios=ratios, clock="adaptive")
    exp = experiment_from_text(text, source="<adaptive nests>")
    assert exp.root.run.adaptive_nest_lattice is True
    assert "# NESTS: adaptive_nest_lattice = true" in text


def test_the_nest_lattice_stays_off_without_nests_or_on_the_fixed_clock():
    for text in (render(dx=3000., clock="adaptive"), render(dx=12000., ratios=(4,), clock="fixed")):
        assert "adaptive_nest_lattice" not in text
        assert experiment_from_text(text, source="<x>").root.run.adaptive_nest_lattice is False
