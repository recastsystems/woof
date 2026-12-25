"""A checkpoint of the default global physics goes on with another time step. To 0.7.13 a run that had stopped on an
instability at hour 60 could take a shorter step only from hour 0."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import restart_resplit as rs, restart_step
from woof.hex.drivers import samehost_restart_v841 as restart
from woof.hex.drivers.run_cuda_v841_forecast import CHECKPOINT_SCHEMA
from woof.hex.state import PrognosticState

from test_restart_resplit import CELLS, EDGES, LEVELS, layouts, whole

HOURS = {"start_time": "2026-12-20_12:00:00", "valid_times": {}}


def host(dt, suite="gfs_v17"):
    """The configuration and constructor values behind a run's identity, as a forecast of ``dt`` steps holds them."""
    return {"configuration": {"config_dt": dt, "config_bldt_seconds": dt, "config_cudt_seconds": dt, "suite": suite},
            "constructor": {"dt": dt, "identity_sha256": f"id{dt}", "radiation_seconds": 3600.0,
                            "pbl_cadence": {"steps": 1, "seconds": dt}, "arrays": {"lat": "same"}}}


def identity(dt, suite="gfs_v17"):
    return {"grid_sha256": "g", "configuration_sha256": f"c{dt}{suite}", "constructor_sha256": f"k{dt}{suite}",
            "layouts_sha256": "l", "part_sha256": "p"}


def schedule(dt):
    return {**HOURS, "steps": int(4 * 3600 / dt), "dt_seconds": dt}


def written(ranks, dt=360.0, step=20):
    """A checkpoint of ``ranks`` cards at 2 h, with a GFS group's clock and settings."""
    source = whole()
    seconds = step * dt
    source["state"]["time_seconds"] = seconds
    source["forcing"] = {"rthdynten": source["state"]["rho"], "rqvdynten": source["state"]["rho"], "time_seconds": seconds}
    seam = source["backend_state"]["seam"]
    seam["identity"] = {"n_columns": CELLS, "dt": dt, "stepra": 10, "stepbl": 1, "stepcu": 1, "suite": "gfs_v17"}
    seam["scalars"].update(step_index=step, elapsed_seconds=seconds)
    pool = seam["scalars"]["gfs_v17_host"]
    pool.update(dt=dt, kdt=step)
    pool["scalars"].update(timestep_for_physics=dt, timestep_for_dynamics=dt, period_of_shortwave_radiation_calls=3600.0,
                           period_of_longwave_radiation_calls=3600.0,
                           number_of_timesteps_between_shortwave_radiation_calls=10,
                           number_of_timesteps_between_longwave_radiation_calls=10)
    entries = rs.cut({"ranks": [{**source, rs.COLUMNS: rs._every(CELLS, EDGES)}]}, [rs.columns(rank) for rank in ranks])
    return {"schema": restart.SCHEMA, restart.RANK_COUNT: len(ranks), rs.KEY: 1, "identity": identity(dt),
            "identity_detail": host(dt), "ranks": entries, "step": step, "valid_time": "2026-12-20_14:00:00",
            "dt_seconds": dt}


@pytest.mark.parametrize("dt,step,between", [(300.0, 24, 12), (180.0, 40, 20), (720.0, 10, 5)])
def test_the_clock_is_counted_again_and_nothing_else_moves(dt, step, between):
    held = written(layouts(2))
    before = copy.deepcopy(held)
    now = restart_step.retimed(held, dt=dt, expected=identity(dt), detail=host(dt))
    assert now["step"] == step and now["dt_seconds"] == dt and now["valid_time"] == held["valid_time"]
    assert restart.validate(now, expected=identity(dt), schedule=schedule(dt), rank_count=2) == step
    for old, new in zip(before["ranks"], now["ranks"]):
        assert new["state"]["time_seconds"] == new["forcing"]["time_seconds"] == 7200.0
        for name in ("rho", "rho_theta", "rho_u", "scalars"):
            assert np.array_equal(new["state"][name], old["state"][name])
        seam, was = new["backend_state"]["seam"], old["backend_state"]["seam"]
        assert seam["scalars"]["step_index"] == step and seam["scalars"]["elapsed_seconds"] == 7200.0
        pool = seam["scalars"]["gfs_v17_host"]
        assert (pool["kdt"], pool["dt"], pool["scalars"]["timestep_for_dynamics"]) == (step, dt, dt)
        assert pool["scalars"]["number_of_timesteps_between_longwave_radiation_calls"] == between
        assert np.array_equal(pool["surface"], was["scalars"]["gfs_v17_host"]["surface"])
        assert all(np.array_equal(seam["arrays"][name], was["arrays"][name]) for name in was["arrays"])


def test_it_goes_on_other_cards_and_another_step_at_once():
    held = restart_step.retimed(written(layouts(2)), dt=300.0, expected=identity(300.0), detail=host(300.0))
    other = {**identity(300.0), "layouts_sha256": "three", "part_sha256": "three"}
    fresh = layouts(3, seed=5)
    cut = rs.for_ranks(held, fresh, other)
    assert restart.validate(cut, expected=other, schedule=schedule(300.0), rank_count=3) == 24
    assert all(entry["backend_state"][restart_step.KEY] == 360.0 and entry["backend_state"][rs.CUT] for entry in cut["ranks"])
    one = rs.for_one_card(held, schema=CHECKPOINT_SCHEMA, n_cells=CELLS, n_edges=EDGES,
                          expected=rs.host_identity(identity(300.0)))
    assert one["step"] == 24 and one["state"].time_seconds == 7200.0 and restart_step.changed_again(one)


def test_one_cards_checkpoint_takes_the_step_too():
    entry = rs.cut(written([SimpleNamespace(**vars(layouts(1)[0]))]), [rs._every(CELLS, EDGES)])[0]
    state = PrognosticState(**{name: entry["state"][name] for name in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")},
                            time_seconds=7200.0)
    held = {"schema": CHECKPOINT_SCHEMA, "step": 20, "dt_seconds": 360.0, "n_cells": CELLS, "n_edges": EDGES, "state": state,
            "backend_state": entry["backend_state"], "gf_dynamics_tendencies": None,
            rs.HOST_IDENTITY: rs.host_identity(identity(360.0)), "identity_detail": host(360.0)}
    now = restart_step.retimed(held, dt=240.0, expected=rs.host_identity(identity(240.0)), detail=host(240.0))
    assert now["step"] == 30 and now[rs.HOST_IDENTITY] == rs.host_identity(identity(240.0))
    assert now["state"].rho is state.rho and now["state"].time_seconds == 7200.0
    assert held["step"] == 20                                          # the caller's own is left as it was


def test_the_step_it_was_written_with_is_left_alone():
    held = written(layouts(2))
    assert restart_step.retimed(held, dt=360.0, expected=identity(360.0), detail=host(360.0)) is held


def test_a_step_that_does_not_reach_the_instant_is_refused_with_one_that_does():
    with pytest.raises(ValueError, match="stands at 7200 s of the forecast, which steps of 350 s do not reach; --dt 300 does"):
        restart_step.steps_to(7200.0, 350.0)
    assert restart_step.steps_to(5400.0, 337.5) == 16


def test_another_configuration_is_still_refused_by_name():
    held = written(layouts(2))
    now = restart_step.retimed(held, dt=300.0, expected=identity(300.0, "other"), detail=host(300.0, "other"))
    with pytest.raises(ValueError, match="configuration/suite"):
        restart.validate(now, expected=identity(300.0, "other"), schedule=schedule(300.0), rank_count=2,
                         detail=host(300.0, "other"))


def test_the_physics_takes_the_live_step_and_no_other_name():
    live = {"dt": 300.0, "stepra": 12, "stepbl": 1, "stepcu": 1, "suite": "a", "n_columns": 9}
    was = {"dt": 360.0, "stepra": 10, "stepbl": 1, "stepcu": 1, "suite": "a", "n_columns": 9}
    assert restart_step.rebind(was, live) == live
    assert restart_step.rebind({**was, "suite": "b"}, live) != live and restart_step.rebind({**was, "n_columns": 8}, live) != live
