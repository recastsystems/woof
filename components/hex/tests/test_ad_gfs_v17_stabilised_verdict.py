# SPDX-License-Identifier: Apache-2.0
"""adjoint-test --suite gfs_v17 under woof's adjoint stabilisation (WOOF_AD_STABILIZE=1): the gradient is the
derivative of the held and damped model, so its Taylor part is judged in the band its own window's exact tangent sets
(woof.hex.ad.gfs_v17_verdict stabilised_band, stabilised_verdict), and the line names the policy.

THE CASE (published woof hex 0.7.8 with gpuwm 3.0.16, 240 km x1.10242, 55 levels, 1 step of 1200 s from GFS
2026-12-12 00Z, theta_m box mean, the door's default bump): its receipt's ladder below.  The forward the gradient is
checked against is the same model with and without the stabilisation (the plain run's J(x0 +/- h d) are the same
words), and the plain run's exact slope along the bump is 0.048541356; the stabilised slope is 0.050365649.  The
door printed "gfs_v17 check FAIL", exit 3, with a steady 0.954 to 0.968 at all 9 sizes and no word of the policy."""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex.ad import gfs_v17_door as door
from woof.hex.ad import gfs_v17_verdict as V

#: (h, J(x0 + h d), J(x0 - h d), <g, x(h) - x0> / h, (<g, x(h) - x0> - <g, x(-h) - x0>) / 2h), the stabilised receipt
ROWS = [
    (1.0, 389.21536917470513, 389.11834723042847, 0.05036533069556544, 0.050365331153475495),
    (0.31622776601683794, 389.1809774943829, 389.1502771104251, 0.05036492137714765, 0.05036492576328136),
    (0.1, 389.1703655020153, 389.1606626526666, 0.050362785303474496, 0.050362785303474496),
    (0.03162277660168379, 389.16703701700635, 389.1639730899324, 0.05034661220617225, 0.05034661220617225),
    (0.01, 389.1659872061123, 389.16501865406104, 0.05031927477332566, 0.05031927477332566),
    (0.0031622776601683794, 389.1656553083541, 389.16535003058067, 0.05024523012534863, 0.05024523012534863),
    (0.001, 389.1655507504629, 389.16545409675246, 0.050086800424694704, 0.050086800424694704),
    (0.00031622776601683794, 389.1655174087655, 389.1654876166435, 0.04936663738609497, 0.04936663738609497),
    (0.0001, 389.1655070775273, 389.1654979066394, 0.04736495071443187, 0.04736495071443187),
]
J0, FLOOR, BAR = 389.1655022547445, 6.159112754763298e-06, 0.01
STABILISED, EXACT = 0.05036564853145241, 0.048541356284806575
#: what cf89c2838 (rc/0.7.9) printed for this case
OLD_LINE_HEAD = "woof hex adjoint-test: gfs_v17 check FAIL: dot -0.05 roundings"


def judged(exact: float, stabilised: float = STABILISED) -> dict:
    """The door's Taylor part under the stabilisation, on the receipt's forwards (as _adjoint_test runs it)."""
    band = V.stabilised_band(exact, stabilised, BAR)
    scale = band["factor"] if band else 1.0
    by_h = {h: (jp, jm, dp * h, dp * h - 2.0 * h * dc) for h, jp, jm, dp, dc in ROWS}
    doc = V.centred_ladder(lambda h: by_h[abs(h)][0 if h > 0 else 1], J0, stabilised * scale, [r[0] for r in ROWS],
                           FLOOR, BAR, realised=lambda h: scale * by_h[abs(h)][2 if h > 0 else 3])
    return V.stabilised_verdict(doc, band)


def test_the_stabilised_check_agrees_inside_the_band_its_exact_tangent_sets_and_says_so():
    band = V.stabilised_band(EXACT, STABILISED, BAR)
    assert band["factor"] == pytest.approx(EXACT / STABILISED)
    assert band["low"] == pytest.approx(0.963779 * 0.99, abs=1e-6)
    assert band["high"] == pytest.approx(0.963779 * 1.01, abs=1e-6)
    tay = judged(EXACT)
    assert tay["verdict"] == V.STABILISED_AGREES
    assert V.exit_code(tay["verdict"]) == 0 and V.is_offered(tay["verdict"])
    inside = [r["stabilised_ratio"] for r in tay["rows"]
              if tay["agreement"]["h_smallest"] <= r["h"] <= tay["agreement"]["h_largest"]]
    assert tay["agreement"]["sizes"] >= 3 and all(band["low"] <= x <= band["high"] for x in inside)
    assert min(r["stabilised_ratio"] for r in tay["rows"]) == pytest.approx(0.954197, abs=2e-4)
    assert "band 0.9541" in tay["reason"] and "a factor 0.963779" in tay["reason"]
    verdict = V.overall({"dot": V.PASS, "taylor": tay["verdict"], "zero": V.PASS})
    line = V.line("adjoint-test", verdict, [V.STABILISED_POLICY, f"gradient against the forward from x0 +/- h d: "
                                            f"{tay['verdict']}: {tay['reason']}"])
    assert line.startswith("woof hex adjoint-test: gfs_v17 check STABILISED AGREES: WOOF_AD_STABILIZE=1")
    assert "held and damped model" in line and not line.startswith(OLD_LINE_HEAD)
    assert V.exit_code(verdict) == 0


def test_a_ratio_outside_the_band_still_fails():
    # judged as if the stabilisation changed nothing (the band 0.99 to 1.01): the steady 0.96 is outside it
    assert judged(STABILISED)["verdict"] == V.FAIL
    # a band set 5 % away from what the exact tangent says
    assert judged(EXACT * 1.05)["verdict"] == V.FAIL
    assert judged(EXACT * 0.95)["verdict"] == V.FAIL


def test_no_band_without_a_readable_exact_slope():
    for exact in (0.0, -EXACT, float("nan")):
        assert V.stabilised_band(exact, STABILISED, BAR) is None
        assert judged(exact)["verdict"] == V.NOT_JUDGEABLE
    assert V.exit_code(V.NOT_JUDGEABLE) == 4


def test_the_plain_verdicts_are_unchanged():
    assert V.overall({"dot": V.PASS, "taylor": V.AGREES, "zero": V.PASS}) == V.AGREES
    assert V.overall({"dot": V.FAIL, "taylor": V.STABILISED_AGREES, "zero": V.PASS}) == V.FAIL
    assert [V.exit_code(v) for v in (V.PASS, V.AGREES, V.FAIL, V.NOT_JUDGEABLE)] == [0, 0, 3, 4]
    assert "WOOF_AD_STABILIZE" not in V.line("adjoint-test", V.AGREES, ["dot 0.1 roundings"])


class _Policy:
    def __init__(self, enabled):
        self.enabled = enabled


class _Window:
    """What exact_tangent touches of the window: the policy it records and steps the tangent under."""

    def __init__(self):
        self.stabilize_policy = _Policy(True)
        self.physics_op = type("Op", (), {})()
        self.physics_op.stabilize_policy = self.stabilize_policy
        self.phase2 = None
        self.seen = []

    def record_forward(self, steps):
        self.seen.append(("forward", steps, self.stabilize_policy.enabled, self.physics_op.stabilize_policy.enabled))

    def run_tl(self, d):
        self.seen.append(("tangent", self.stabilize_policy.enabled, self.physics_op.stabilize_policy.enabled))
        return {k: 2.0 * np.asarray(v) for k, v in d.items()}


def test_the_exact_tangent_runs_with_the_policy_off_and_puts_it_back():
    pytest.importorskip("cupy")      # the code under test imports it
    r = object.__new__(door.Run)
    r.window, r.steps, r.door, r.stages = _Window(), 1, "adjoint-test", []
    pol = r.window.stabilize_policy
    assert door.stabilised(r)
    out = r.exact_tangent({"rho_theta": np.ones(3)})
    assert r.window.seen == [("forward", 1, False, False), ("tangent", False, False)]
    assert r.window.stabilize_policy is pol and r.window.physics_op.stabilize_policy is pol
    assert np.array_equal(out["rho_theta"], 2.0 * np.ones(3))
    r.window.run_tl = lambda d: (_ for _ in ()).throw(RuntimeError("tangent"))
    with pytest.raises(RuntimeError):
        r.exact_tangent({"rho_theta": np.ones(3)})
    assert r.window.stabilize_policy is pol and r.window.physics_op.stabilize_policy is pol
    r.window.stabilize_policy = _Policy(False)
    assert not door.stabilised(r)
    assert not door.stabilised(object())   # a run with no window: the plain door
