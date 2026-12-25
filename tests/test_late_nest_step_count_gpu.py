"""A nest that starts after the run counts its own steps from 1.

WRF sets ``grid%itimestep = 0`` when a domain starts (start_em.F), so a nest's
first step is step 1 whenever the nest starts, and every first-step branch
runs on it.  Counted from the start of the run instead, a nest born at 24 s
with a 2 s step called its first step number 13: MYNN never seeded its
turbulent kinetic energy and grew it from its floor of 1e-4 m2/s2 (0.003 m2/s2
on the third step where the seeded column has 25), P3 skipped its first-step
saturation adjustment, and the surface layers skipped their first guess.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

BIRTH_S = 24.0


@pytest.mark.parametrize("state,step", [
    (dict(elapsed_seconds=0.0), 1),
    (dict(elapsed_seconds=24.0), 13),
    (dict(elapsed_seconds=24.0, domain_start_offset=24.0), 1),
    (dict(elapsed_seconds=30.0, domain_start_offset=24.0), 4),
    # The filter's own epoch rules while it is set, a pass before the
    # analysis (negative) and one at zero included.
    (dict(elapsed_seconds=-300.0, _dfi_physics_epoch=-300.0, domain_start_offset=0.0), 1),
    (dict(elapsed_seconds=4.0, _dfi_physics_epoch=0.0, domain_start_offset=2.0), 3),
])
def test_the_step_count_starts_with_the_domain(state, step):
    from woof.core.domain_step import domain_elapsed, domain_itimestep
    state = SimpleNamespace(**state)
    assert domain_itimestep(state, 2.0) == step
    assert domain_elapsed(state) == 2.0 * (step - 1)


def _late_nest(steps, observe, **physics):
    """A 48 x 48 nest at 2 s born 24 s into a 96 x 96 run at 6 s."""
    from woof.core import physics as driver_module
    from woof.core import streaming
    from woof.core.nest import NestCoupler
    from woof.core.nest_spawn import SpawnConfig
    from woof.core.spawn_runner import SpawnRunner
    from woof.ingest.lateral_bc import bind_lateral_boundary_clock
    from woof.runtime import walk_spawn_legs
    from tilestream import test_moving_nest as moving
    from tilestream import test_nest_executor as executor

    saved = executor.I_PARENT_START, executor.J_PARENT_START, executor.PARENT_DT
    executor.I_PARENT_START = executor.J_PARENT_START = 41
    executor.PARENT_DT = 6.0
    compute = driver_module.PhysicsDriver.compute

    def watched(self, state, cfg, *args, **kwargs):
        result = compute(self, state, cfg, *args, **kwargs)
        observe(int(cfg.grid_id), self, state)
        return result

    class Preparer:
        def __init__(self):
            self.prepared_by_grid_id = {}

        def __call__(self, initialized, child_dc, _parent):
            moving._preparer(initialized.state, child_dc, initialized.grid,
                             moving.START_TIME)
            streaming.prime_lazy_carriers(initialized.state, child_dc.run)
            self.prepared_by_grid_id[int(child_dc.grid_id)] = SimpleNamespace(
                static_fields=None)

    try:
        cfg = moving.parent_cfg(nx=96, ny=96, nz=24, dt=6.0, run_seconds=steps * 6.0,
                                radt_minutes=0.5, cudt_minutes=0.5, **physics)
        state, geography = moving.build_parent(
            cfg, boundaries=moving.domain_boundaries(cfg, seconds=21600.0))
        exp = executor.experiment(cfg, moving.child_cfg(cfg, nx=48, ny=48), steps=steps)
        exp = replace(exp, domains=(
            replace(exp.domains[0], history_interval_s=24.0),
            replace(exp.domains[1], spawn=SpawnConfig(trigger="time", at_s=BIRTH_S))))
        runner = SpawnRunner.from_experiment(exp, on_child_built=Preparer())
        model = executor.assemble(runner.active, state, geography.grid)
        model._prepared_by_grid_id = {1: SimpleNamespace(static_fields=None)}
        bind_lateral_boundary_clock(model.root.state, model.root.clock)
        driver_module.PhysicsDriver.compute = watched
        walk_spawn_legs(
            model, exp, None, spawn_runner=runner, writers=None, lbc_interval_s=None,
            coupler_factory=lambda node, feedback=0: NestCoupler(node, feedback=feedback),
            spawned_stepper_factory=lambda *_a: None, validate_state=True,
            pool_trim_per_period=False)
        return model
    finally:
        driver_module.PhysicsDriver.compute = compute
        executor.I_PARENT_START, executor.J_PARENT_START, executor.PARENT_DT = saved


@pytest.mark.gpu
def test_a_nest_born_late_starts_mynn_turbulence_as_its_parent_did():
    cp = pytest.importorskip("cupy")
    seen = {}

    def observe(grid_id, driver, state):
        rows = seen.setdefault(grid_id, [])
        if len(rows) < 3:
            rows.append((float(state.elapsed_seconds),
                         float(cp.max(driver.fields["qke"][:8])),
                         float(cp.mean(driver.fields["qke"][0]))))

    _late_nest(6, observe, bl_pbl_physics=5, sf_sfclay_physics=5)
    parent, nest = seen[1], seen[2]
    assert parent[0][0] == 0.0 and nest[0][0] == BIRTH_S
    # On its first steps the nest carries turbulence of the size its parent had
    # on its own first steps over the same ground, not the scheme's floor.
    for (_, parent_max, parent_low), (_, nest_max, nest_low) in zip(parent, nest):
        assert nest_max > 0.3 * parent_max, (parent, nest)
        assert nest_low > 0.3 * parent_low, (parent, nest)


@pytest.mark.gpu
def test_a_nest_born_late_gives_p3_its_first_step():
    pytest.importorskip("cupy")
    first = {}

    def observe(grid_id, _driver, state):
        first.setdefault(grid_id, []).append(getattr(state, "p3_itimestep", None))

    _late_nest(6, observe, mp_physics=50)
    # Read inside each step before P3 runs: none yet, then its own 1 and 2.
    assert first[2][:3] == [None, 1, 2]


@pytest.mark.gpu
def test_a_nest_born_late_averages_its_own_samples_between_its_frames(monkeypatch):
    """T2MEAN and T2MIN of a nest born at 24 s, minute by minute, against the 2 m temperatures it had.

    Counted from the run's start the first minute divided the sum of 18 steps by 30 and took its minimum from the zero
    the array starts with."""
    cp = pytest.importorskip("cupy")
    from woof import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's step counts")
    monkeypatch.setattr(numerics, "_mode", "fast")
    samples, closed = [], []

    def observe(grid_id, driver, state):
        if grid_id != 2:
            return
        now = float(state.elapsed_seconds)
        if now in (60.0, 120.0):
            mean, low = (cp.asnumpy(state.existing_scratch(n)).astype(np.float64) for n in ("t2mean", "t2min"))
            closed.append((len(samples), np.abs(mean - np.mean(samples, axis=0)).max(),
                           np.abs(low - np.min(samples, axis=0)).max()))
            samples.clear()
        samples.append(cp.asnumpy(driver.fields["t2"]).astype(np.float64))

    _late_nest(22, observe, output_diagnostics=1, diag_int=1, wind_int=1)
    assert [n for n, *_ in closed] == [18, 30]
    assert max(error for _, *errors in closed for error in errors) < 0.01, closed
