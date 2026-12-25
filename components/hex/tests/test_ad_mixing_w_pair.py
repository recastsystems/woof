# SPDX-License-Identifier: Apache-2.0
"""The two filters of the vertical velocity, as the forecast's step launches them, on every row of their tendency.

The step makes the mixing tendency of the vertical velocity as zeros of nlev+1 rows; ``w_filter_lap2_v841_f32`` writes
its rows 0 .. nlev-1 (row 0 as zero) and ``w_filter_lap4_v841_f32`` adds to rows 1 .. nlev-1 of the same array
(woof.hex.cuda_horizontal_v841.CudaHorizontalV841.compute_dry_mixing_tendencies_v841).  So the fourth-order filter
leaves the first and the last row of an array it takes in and out.  On those two rows the transpose of its tangent is
the identity; its generated reverse hands back no gradient there, and the rule table passes it through
(PARTIAL_INOUT_IDENTITY; tests/test_ad_mixing_rules.py judges that one rule on every row).

THE BREAKAGE THIS PREVENTS: the dynamics adds the whole tendency, its end rows included, to the tendency of the
vertical velocity, so a gradient does arrive on those two rows.  If the pair treated them differently in its tangent
and in its reverse, the gradient of the state would be wrong with every single-rule check green.  Here the pair is
launched as the step launches it and judged with a weight on EVERY row: in the step the two rows are zeros that depend
on nothing (their tangent is exactly zero), and the pair's reverse is the transpose of the pair's tangent.

Runs on the real 120 km mesh (x1.40962) with the fields of tests/test_ad_mixing_rules.py, in binary64 and binary32.
"""
from __future__ import annotations

import importlib.util
import zlib
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu   # the case it borrows from test_ad_mixing_rules.py is built on a card
_RULES = Path(__file__).resolve().with_name("test_ad_mixing_rules.py")
LAP2 = "w_filter_lap2_v841_f32"
LAP4 = "w_filter_lap4_v841_f32"
#: argument places (generated/manifest.json): the second-order filter's state inputs and its two outputs, and the
#: fourth-order filter's second Laplacian (in) and tendency (in and out)
LAP2_STATE = (0, 1, 2)          # vertical_velocity, rho_edge, kdiff
LAP2_DELSQ, LAP2_TEND = 14, 15
LAP4_DELSQ, LAP4_TEND = 0, 12


def _rules():
    spec = importlib.util.spec_from_file_location("_mixing_rules_case", _RULES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pair():
    rules = _rules()
    case = rules._build_case()
    cp = case["cp"]
    lap2, _, in2, meta2, d2, _ = rules._setup(case, LAP2)
    lap4, _, in4, meta4, _, _ = rules._setup(case, LAP4)
    assert sorted(d2) == list(LAP2_STATE)
    assert in2[LAP2_TEND].shape == in4[LAP4_TEND].shape == (rules.NLEV + 1, in2[LAP2_DELSQ].shape[1])
    # as the step makes them: the tendency is zeros before the second-order filter
    assert not bool(cp.any(in2[LAP2_TEND])) and not bool(cp.any(in2[LAP2_DELSQ]))
    rng = np.random.default_rng(zlib.crc32(b"the two filters of the vertical velocity"))
    weights = {"tendency": np.ascontiguousarray(rng.standard_normal(in4[LAP4_TEND].shape)),
               "delsq": np.ascontiguousarray(rng.standard_normal(in2[LAP2_DELSQ].shape))}
    return {"cp": cp, "lap2": (lap2, in2, meta2, d2), "lap4": (lap4, in4, meta4), "weights": weights,
            "dot": rules._dot}


def _forward(pair):
    """The pair's forward as the step runs it: the second-order filter's two outputs are the fourth-order's inputs."""
    lap2, in2, meta2, _ = pair["lap2"]
    lap4, in4, meta4 = pair["lap4"]
    out2 = lap2.fwd(dict(in2), meta2, precision="f32")
    at4 = dict(in4)
    at4[LAP4_DELSQ], at4[LAP4_TEND] = out2[LAP2_DELSQ], out2[LAP2_TEND]
    return at4, lap4.fwd(dict(at4), meta4, precision="f32")[LAP4_TEND]


def test_the_step_hands_the_fourth_order_filter_zeros_on_the_two_rows_it_leaves(pair):
    cp = pair["cp"]
    at4, tendency = _forward(pair)
    for label, array in (("handed to the fourth-order filter", at4[LAP4_TEND]), ("after it", tendency)):
        assert not bool(cp.any(array[0])) and not bool(cp.any(array[-1])), (
            f"the tendency {label} is not zero on an end row")
    assert bool(cp.any(tendency[1:-1])), "the filters wrote nothing"


@pytest.mark.parametrize("precision, bar", [("f64", 1.0e-11), ("f32", 1.0e-4)])
def test_the_pair_s_reverse_is_the_transpose_of_its_tangent_with_a_weight_on_every_row(pair, precision, bar):
    cp = pair["cp"]
    lap2, in2, meta2, d2 = pair["lap2"]
    lap4, _, meta4 = pair["lap4"]
    at4, _ = _forward(pair)
    w_tend, w_delsq = pair["weights"]["tendency"], pair["weights"]["delsq"]
    assert np.abs(w_tend[0]).max() > 1.0 and np.abs(w_tend[-1]).max() > 1.0   # the end rows are weighted

    # tangent: the state through the second-order filter, its two outputs through the fourth-order filter
    t2 = lap2.jvp(dict(in2), {i: cp.asarray(v) for i, v in d2.items()}, meta2, precision=precision)
    t4 = lap4.jvp(dict(at4), {LAP4_DELSQ: t2[LAP2_DELSQ], LAP4_TEND: t2[LAP2_TEND]}, meta4, precision=precision)
    t_tend, t_delsq = cp.asnumpy(t4[LAP4_TEND]), cp.asnumpy(t2[LAP2_DELSQ])
    assert not t_tend[0].any() and not t_tend[-1].any(), "the tangent of the tendency is not zero on an end row"
    assert t_tend[1:-1].any() and t_delsq.any()

    # reverse: the weights back through the fourth-order filter, then through the second-order filter
    g4 = lap4.bwd(dict(at4), {LAP4_TEND: cp.asarray(w_tend)}, meta4, precision=precision)
    back = {LAP2_DELSQ: g4[LAP4_DELSQ] + cp.asarray(w_delsq, dtype=g4[LAP4_DELSQ].dtype), LAP2_TEND: g4[LAP4_TEND]}
    g2 = {i: cp.asnumpy(g) for i, g in lap2.bwd(dict(in2), back, meta2, precision=precision).items()}

    left = float(np.sum(w_tend * t_tend.astype(np.float64)) + np.sum(w_delsq * t_delsq.astype(np.float64)))
    right = pair["dot"](g2, d2)
    size = float(np.sum(np.abs(w_tend * t_tend)) + np.sum(np.abs(w_delsq * t_delsq)))
    assert left != 0.0 and size > 0.0
    assert abs(left - right) <= bar * size, (
        f"the two filters of the vertical velocity: <w, J d> {left!r} against <J^T w, d> {right!r} ({precision})")
