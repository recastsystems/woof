"""The jolt gate grades only well-formed evidence: malformed receipts fail with a reason, never pass.

THE BREAKAGE THIS PREVENTS: ``evaluate`` took ``max`` over each window's peaks and over the move budgets
without checking them. Balanced rows of w = dpdt = -1 against fixed rows of +1 gave a jolt of -1 and
passed; a NaN peak was masked by ``max``; a move budget with no timestamp, a substituted tracer, a missing
arm, or a timestamp of 10**400 (OverflowError) either passed or raised instead of returning a verdict.
"""
import math

import pytest

from woof.hex.moving_jolt_check import MOVE_STEPS, STEPS, evaluate


def _budget(error=0.0, *, time=None, tracers=None):
    value = dict(before=1.0, after=1.0 + error, absolute_error=error)
    row = dict(mass=value, theta_mass=value, tracers={"passive": value} if tracers is None else tracers)
    if time is not None:
        row["time"] = time
    return row


_UNSET = object()


def _arm(scale, error=0.0, *, peak=_UNSET):
    rows = [dict(time=(i + 1) * 30.0, w=1.0, dpdt=1.0) for i in range(STEPS)]
    for step in MOVE_STEPS:
        rows[step] = dict(time=(step + 1) * 30.0, w=scale, dpdt=scale)
    if peak is not _UNSET:
        rows[MOVE_STEPS[0] + 1] = dict(time=(MOVE_STEPS[0] + 2) * 30.0, w=peak, dpdt=1.0)
    budgets = [_budget(error, time=s * 30.0) for s in MOVE_STEPS]
    return dict(rows=rows, budgets=budgets)


def _verdict(results):
    return evaluate(results, limit=1.5, budget=1e-9)["verdict"]


def test_well_formed_balanced_arm_passes():
    verdict = _verdict(dict(fixed=_arm(1.0), baseline=_arm(16.0), balanced=_arm(1.01, 3e-10)))
    assert verdict["passed"], verdict.get("reasons")
    assert verdict["balanced_worst_jolt"] == 1.01
    assert "reasons" not in verdict


@pytest.mark.parametrize("peak", [-1.0, float("nan"), float("inf"), 10**400, "x", None])
def test_invalid_peak_in_a_window_fails(peak):
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=_arm(1.0, peak=peak)))
    assert verdict["passed"] is False
    assert any("invalid or negative row metrics" in r for r in verdict["reasons"])


def test_all_negative_balanced_peaks_against_positive_fixed_fail():
    balanced = _arm(1.0)
    balanced["rows"] = [dict(r, w=-1.0, dpdt=-1.0) for r in balanced["rows"]]
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=balanced))
    assert verdict["passed"] is False
    assert math.isnan(verdict["balanced_worst_jolt"])


def test_zero_or_negative_reference_peak_fails():
    fixed = _arm(1.0)
    fixed["rows"] = [dict(r, w=0.0) for r in fixed["rows"]]
    verdict = _verdict(dict(fixed=fixed, balanced=_arm(1.0)))
    assert verdict["passed"] is False
    assert any("invalid w jolt ratio" in r for r in verdict["reasons"])


@pytest.mark.parametrize("missing", ["fixed", "balanced"])
def test_missing_arm_fails_with_a_reason(missing):
    results = dict(fixed=_arm(1.0), balanced=_arm(1.0))
    del results[missing]
    verdict = _verdict(results)
    assert verdict["passed"] is False
    assert any(f"'{missing}'" in r for r in verdict["reasons"])


def test_short_window_fails():
    balanced = _arm(1.0)
    del balanced["rows"][MOVE_STEPS[-1] + 5:]
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=balanced))
    assert verdict["passed"] is False


@pytest.mark.parametrize("times", [
    [None, 1200.0, 1800.0],            # missing
    [600.0, 600.0, 1800.0],            # duplicate
    [600.0, 1200.0, float("nan")],     # not finite
    [600.0, 1200.0, 10**400],          # overflows a float
    [600.0, 1200.0, "1800"],           # numeric text is read, so this one passes
])
def test_move_budget_timestamps(times):
    balanced = _arm(1.0)
    balanced["budgets"] = [_budget(time=t) for t in times]
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=balanced))
    if times[-1] == "1800":
        assert verdict["passed"], verdict.get("reasons")
    else:
        assert verdict["passed"] is False
        assert any("timestamp" in r for r in verdict["reasons"])


def test_wrong_number_of_move_budgets_fails():
    balanced = _arm(1.0)
    balanced["budgets"] = balanced["budgets"][:1]
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=balanced))
    assert verdict["passed"] is False
    assert any("move budgets; expected 3" in r for r in verdict["reasons"])


@pytest.mark.parametrize("tracers", [{}, {"other": dict(before=1.0, absolute_error=0.0)}])
def test_missing_or_substituted_tracer_fails(tracers):
    balanced = _arm(1.0)
    balanced["budgets"][1] = _budget(time=MOVE_STEPS[1] * 30.0, tracers=tracers)
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=balanced))
    assert verdict["passed"] is False
    assert math.isnan(verdict["balanced_worst_conservation"]["tracer"])


def test_changed_tracer_inventory_between_moves_fails():
    balanced = _arm(1.0)
    extra = {"passive": dict(before=1.0, absolute_error=0.0), "qv": dict(before=1.0, absolute_error=0.0)}
    balanced["budgets"][2] = _budget(time=MOVE_STEPS[2] * 30.0, tracers=extra)
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=balanced))
    assert verdict["passed"] is False
    assert any("differs from move 0" in r for r in verdict["reasons"])


@pytest.mark.parametrize("error", [float("nan"), float("inf"), 10**400, 2e-9])
def test_invalid_or_leaky_budget_fails(error):
    balanced = _arm(1.0)
    balanced["budgets"][0]["mass"] = dict(before=1.0, absolute_error=error)
    verdict = _verdict(dict(fixed=_arm(1.0), balanced=balanced))
    assert verdict["passed"] is False
    assert any("mass conservation" in r for r in verdict["reasons"])
