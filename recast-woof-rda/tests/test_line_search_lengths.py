"""How far the 4D-Var's line search shortens a step before it gives up."""
from pathlib import Path

import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fourdvar.step_limits import step_lengths  # noqa: E402


def test_a_direction_from_past_steps_is_given_up_after_a_sixteenth():
    assert step_lengths(0, True) == (1.0, 0.5, 0.25, 0.125, 0.0625)


@pytest.mark.parametrize("attempt,first", [(0, 1.0), (1, 0.5)])
def test_steepest_descent_is_followed_to_a_very_short_step(attempt, first):
    got = step_lengths(attempt, False)
    assert got[0] == first and got[-1] == 1 / 256
    assert all(b == a / 2 for a, b in zip(got, got[1:]))


def test_both_solvers_use_it():
    here = Path(__file__).resolve().parents[1] / "woof_rda/engines/fourdvar"
    for name in ("lbfgs_solver.py", "distributed_4dvar.py"):
        assert "alphas_try = step_lengths(attempt, bool(s_hist))" in (here / name).read_text(encoding="utf-8"), name
