"""Reject omissions before the first allocation. Exercise the public solver entry points."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fast.nl4dvar_solver_gpu import solve_nl4dvar_window
from woof_rda.engines.fourdvar.lbfgs_solver import run_preconditioned_lbfgs_window
from woof_rda.engines.fourdvar.distributed_4dvar import run_distributed_r2_lbfgs_window


class Started(Exception):
    pass


class State:
    """A sentinel so the schedule check needs no device."""

    def __getattr__(self, name):
        raise Started(name)


def call(engine, indices, extra=0):
    state = State()
    if engine == "fast":
        reports = [state] * len(indices)
        return solve_nl4dvar_window(
            state,
            state,
            reports + [state] * extra,
            reports,
            indices,
            None,
            None,
            SimpleNamespace(n_steps=300),
        )
    slots = {i: {"z": state} for i in indices}
    if engine == "distributed":
        return run_distributed_r2_lbfgs_window(state, state, slots, 36, comm=state)
    return run_preconditioned_lbfgs_window(state, state, slots, 36)


@pytest.mark.parametrize("engine", ["fast", "inner", "distributed"])
@pytest.mark.parametrize("bad", [-1, 301, 0.75])
def test_unreachable_slot(engine, bad):
    with pytest.raises(ValueError, match="observation step"):
        call(engine, [0, bad])


def test_missing_time_for_last_radar_slot():
    with pytest.raises(ValueError, match="slot"):
        call("fast", [0, 75, 150, 225, 300], extra=1)


@pytest.mark.parametrize("engine", ["fast", "inner", "distributed"])
def test_endpoints(engine):
    steps = [0, 75, 75, 150, 225, 300] if engine == "fast" else [0, 12, 24, 36]
    with pytest.raises(Started):
        call(engine, [np.int32(i) for i in steps])


def test_regional_slots_keep_shipped_times_and_reject_overwrite():
    from woof_rda.engines.window_steps import regional_slot_steps

    assert regional_slot_steps([0, 5, 10, 15], 25.0, 36) == [0, 12, 24, 36]
    with pytest.raises(ValueError, match="same regional step"):
        regional_slot_steps(list(range(16)), 120.0, 8)
