"""Cloud and outgoing-longwave maps are of the time printed on them."""

from dataclasses import dataclass, replace
import textwrap
from types import SimpleNamespace

import pytest

from woof import correct_mode, numerics, radiation_phase
from woof.config import RunConfig
from woof.core.adaptive_clock import _physics_deadline_due
from woof.core.physics import _physics_interval_steps, _radiation_step_due
from woof.io.restart import _require_config_match, configuration_echo

# An exact run and a strict-numerics run (the battery's default) keep WRF's phase, ra_call_offset = 0.
WRF_PHASE = correct_mode.STRICT or numerics.strict_promised()
correct_run_only = pytest.mark.skipif(WRF_PHASE, reason="an exact or strict run keeps WRF's phase")


def _run(**changes):
    values = dict(nx=8, ny=8, nz=8, dx=3000., dy=3000., dt=15., ztop=20000., run_seconds=3600.,
                  ra_lw_physics=4, ra_sw_physics=4, radt=15.0)
    values.update(changes)
    return RunConfig(**values)


@dataclass(frozen=True)
class _Domain:
    grid_id: int
    run: RunConfig


def _domains(raw, **changes):
    domains = (_Domain(1, _run(**changes)), _Domain(2, _run(**changes)))
    return radiation_phase.default_phase(domains, raw)


def _age_at_output(run, minutes):
    """Seconds between the last radiation call's state and a frame written at ``minutes``."""
    stepra = _physics_interval_steps(run.radt, run.dt)
    steps = int(minutes * 60 / run.dt)
    called = [step for step in range(1, steps + 1) if _radiation_step_due(step, stepra, run.radt, run.ra_call_offset)]
    return (steps - (called[-1] - 1)) * run.dt, len(called)


@correct_run_only
@pytest.mark.parametrize("minutes", (15, 30, 60, 540))
def test_a_frame_on_the_interval_is_one_step_old_and_not_fifteen_minutes(minutes):
    before = _run()
    after = _domains({})[0].run
    assert _age_at_output(before, minutes)[0] == 900.0
    assert _age_at_output(after, minutes)[0] == after.dt == 15.0
    assert _age_at_output(after, minutes)[1] - _age_at_output(before, minutes)[1] in (0, 1), "no extra cost"


@correct_run_only
def test_a_phase_written_in_the_configuration_is_kept():
    assert [dc.run.ra_call_offset for dc in _domains({})] == [-1, -1]
    assert [dc.run.ra_call_offset for dc in _domains({"shared": {"ra_call_offset": 0}})] == [0, 0]
    assert [dc.run.ra_call_offset for dc in _domains({"domain": [{"grid_id": 1}, {"grid_id": 2, "ra_call_offset": 0}]})
            ] == [-1, 0]
    # Exact physics, every correction off, keeps WRF's own phase.
    exact = {key: False for key in correct_mode.CORRECTION_KEYS}
    assert _domains({}, **exact)[0].run.ra_call_offset == 0
    # No radiation, radiation every step, and the scheme with a calendar of its own have no phase to choose.
    assert _domains({}, ra_lw_physics=0, ra_sw_physics=0)[0].run.ra_call_offset == 0
    assert _domains({}, radt=0.0, radt_minutes=0.0)[0].run.ra_call_offset == 0
    assert _domains({}, ra_lw_physics=99, ra_sw_physics=99)[0].run.ra_call_offset == 0


def _node(run, ticks, step):
    return SimpleNamespace(cfg=SimpleNamespace(run=run), state=SimpleNamespace(physics=None),
                           clock=SimpleNamespace(ticks=ticks, step_ticks=step,
                                                 spec=SimpleNamespace(start_ticks=0, radt_ticks=900)))


@correct_run_only
def test_an_adaptive_run_computes_radiation_on_the_step_that_reaches_the_interval():
    late, first = _run(ra_call_offset=-1), _run()
    # Steps of 0-20, 20-40, ..., 880-900, 900-920 s, one shortened to land.
    for run, due_at in ((late, (0, 880, 1780)), (first, (0, 900, 1800))):
        due = [t for t in range(0, 1820, 20) if _physics_deadline_due(_node(run, t, 20), "radt")]
        assert tuple(due) == due_at
    # A step that would pass the deadline still calls once.
    assert _physics_deadline_due(_node(late, 890, 40), "radt")
    assert not _physics_deadline_due(_node(late, 930, 40), "radt")


@correct_run_only
def test_a_checkpoint_of_the_earlier_phase_resumes():
    earlier = _run()
    _require_config_match(configuration_echo(earlier), replace(earlier, ra_call_offset=-1), "earlier-checkpoint")


def test_a_run_going_on_from_the_earlier_phase_calls_radiation_at_once():
    late = _run(ra_call_offset=-1)
    driver = SimpleNamespace(radiation_active=True)
    asked = radiation_phase.call_on_the_first_step(driver, late, 0)
    assert asked is (not correct_mode.STRICT) and getattr(driver, "force_radiation_next_step", False) is asked
    for cfg, written in ((late, -1), (_run(), 0), (_run(), -1)):
        driver = SimpleNamespace(radiation_active=True)
        assert not radiation_phase.call_on_the_first_step(driver, cfg, written)
        assert not hasattr(driver, "force_radiation_next_step")


def test_a_streamed_run_going_on_from_the_earlier_phase_calls_radiation_at_once():
    from woof.core.streaming import StreamedDomain

    late = _run(ra_call_offset=-1)
    for header, asked in (({"config": {}}, not correct_mode.STRICT), ({"config": {"ra_call_offset": -1}}, False)):
        driver = SimpleNamespace(radiation_active=True)
        domain = object.__new__(StreamedDomain)
        domain._run = SimpleNamespace(cfg=late, tiles=())
        domain._state = SimpleNamespace(physics=driver)
        domain.scalars = None
        validated = SimpleNamespace(apply=lambda: "info", header=header, restart_only=None, hailcast_version=None)
        assert domain.apply_restart(validated) == "info"
        assert getattr(driver, "force_radiation_next_step", False) is asked


@correct_run_only
def test_a_saved_run_document_names_the_phase_only_when_it_is_not_the_default():
    from dataclasses import asdict
    from woof.experiment import _drop_inert_public_run_keys

    for run, kept in ((_run(ra_call_offset=-1), None), (_run(), 0), (_run(ra_lw_physics=0, ra_sw_physics=0), None)):
        document = asdict(run)
        _drop_inert_public_run_keys(document)
        assert document.get("ra_call_offset") == kept


def test_the_loader_gives_the_phase_to_every_domain(tmp_path):
    from woof.experiment import load_experiment
    from test_output_history_config import _EXPERIMENT

    text = textwrap.dedent(_EXPERIMENT)
    assert "ra_physics = 0" in text
    text = text.replace("ra_physics = 0", "ra_lw_physics = 4\nra_sw_physics = 4\nradt = 15.0", 1)
    path = tmp_path / "exp.toml"
    path.write_text(text, encoding="utf-8")
    exact = correct_mode.resolution_of(load_experiment(path).root.run).mode == correct_mode.PHYSICS_MODE_EXACT
    assert {dc.run.ra_call_offset for dc in load_experiment(path).domains} == {0 if exact or WRF_PHASE else -1}
