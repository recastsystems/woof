# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 door's verdict fails a twin whose dot test or tangent is non-finite, a dot test judged on the
sum-of-squares pair alone, and a report that lacks a record the installed step expects (CPU only).

THE BREAKAGE THIS PREVENTS: (1) sfc_diff pass 1's tangent and adjoint are non-finite on columns with no land or no
ice; its dot test reads NaN, NaN > bar is False, and the door's verdict passed it.  (2) Only the sum-of-squares pair
reached the verdict, and an adjoint error E with E M skew cancels in it for every input (an identity tangent with a
skew-wrong adjoint read 0 there and 281,600 against 0 on the independent pair).  (3) The door gated phase one only
and judged the rows it was handed: a report without the four phase-two slots, or with every row deleted, printed
PASS and exited 0.
"""
from woof.ad.gfs_v17.columns import verdict


def _slot(dot, dev=1e-9):
    return {"slot": "s", "tl_vs_fd_worst_dev": dev, "dot": dot}


def test_nan_dot_fails():
    assert verdict({"slots": [_slot({"rel": float("nan")})]})


def test_nonfinite_words_fail():
    assert verdict({"slots": [_slot({"rel": 0.0, "nonfinite_words": {"x": 3}})]})


def test_nan_tl_vs_fd_fails():
    assert verdict({"slots": [_slot({"rel": 0.0}, dev=float("nan"))]})


#: A report judged on its own rows (a toy, not the installed step: no record of the step is expected of it).
ROWS_ONLY = {"rows": (), "composed": False}


def test_clean_slot_and_slot_without_dot_pass():
    assert not verdict({"slots": [_slot({"rel": 1e-16, "rel_pair": 1e-16}),
                                  _slot({"note": "no active input or output"})]}, expected=ROWS_ONLY)


# -- one_sided_pointwise: a zero tangent on a switch at the trajectory (CPU, NumPy) --------------------------------
def _one_sided():
    import numpy as np
    from woof.ad.gfs_v17.check import one_sided_pointwise
    return np, one_sided_pointwise


def test_zero_tangent_equal_to_one_side_is_a_switch_at_the_trajectory():
    # SA-TKE-EDMF with no radiative heating: radmin = 0, so heating of one sign turns the stratocumulus branch on and
    # the other keeps it off; the twin's zero is the backward difference, and those words are counted on the switch
    np, f = _one_sided()
    t = np.zeros((3, 4))
    fp = np.array([[0.0, 2e-6, 0.0, 0.0], [0.0, 0.0, 0.0, 5e-7], [0.0] * 4])
    fm = np.zeros((3, 4))
    every, npts, cols = f(t, 0.5 * (fp + fm), fp, fm, np.ones((3, 4)), 1e-4)
    assert every and npts == 2 and cols.tolist() == [False, True, False, True]


def test_zero_tangent_that_misses_a_smooth_dependence_fails():
    # both one-sided differences agree with the centred one and not with the zero tangent: a missing derivative
    np, f = _one_sided()
    t = np.zeros((2, 3))
    d = np.full((2, 3), 3e-6)
    every, npts, _ = f(t, d, d * (1 + 1e-9), d * (1 - 1e-9), np.ones((2, 3)), 1e-4)
    assert not every and npts == 0


def test_corner_where_both_sides_leave_the_branch_fails():
    # neither side keeps the branch (both one-sided differences nonzero): no word may pass on a side
    np, f = _one_sided()
    t = np.zeros((1, 2))
    every, _, _ = f(t, np.array([[1.5e-6, 0.0]]), np.array([[2e-6, 0.0]]), np.array([[1e-6, 0.0]]), np.ones((1, 2)), 1e-4)
    assert not every


def test_smooth_agreement_has_no_switch_words():
    np, f = _one_sided()
    t = np.array([[1.0, -2.0], [3.0, 4.0]])
    every, npts, cols = f(t, t.copy(), t * (1 + 1e-9), t * (1 - 1e-9), np.ones((2, 2)), 1e-4)
    assert every and npts == 0 and not cols.any()


def test_corner_whose_sides_differ_at_every_size_is_a_switch_at_the_trajectory():
    # radmin = 0 and a heating perturbation of either sign turns the stratocumulus branch on: the forward has no
    # derivative there (its forward and backward differences differ by the same gap at both sizes)
    np, f = _one_sided()
    t = np.zeros((1, 2))
    fp, fm = np.array([[2e-6, 0.0]]), np.array([[1e-6, 0.0]])
    every, npts, cols = f(t, 0.5 * (fp + fm), fp, fm, np.ones((1, 2)), 1e-4, (fp.copy(), fm.copy(), np.ones((1, 2)), 1e-5))
    assert every and npts == 1 and cols.tolist() == [True, False]


def test_smooth_curvature_is_not_a_corner():
    # a missed smooth dependence with curvature: the gap between the sides shrinks tenfold with the size: fails
    np, f = _one_sided()
    t = np.zeros((1, 1))
    d = np.full((1, 1), 3e-6)
    y = np.full((1, 1), 1e-3)
    every, _, _ = f(t, d, d + 1e-8, d - 1e-8, y, 1e-4, (d + 1e-9, d - 1e-9, y, 1e-5))
    assert not every


def test_unbounded_one_sided_derivative_is_a_switch_at_the_trajectory():
    # the stratocumulus downdraught starts with a velocity that goes as the square root of the radiative cooling, so at
    # radmin = 0 the forward moves as sqrt(h): its differences grow as the size shrinks; no derivative exists there
    np, f = _one_sided()
    t = np.zeros((1, 1))
    y = np.full((1, 1), 1e-3)
    fp, fm = np.full((1, 1), 1e-2), np.full((1, 1), 0.3e-2)
    every, npts, _ = f(t, 0.5 * (fp + fm), fp, fm, y, 1e-4, (fp * 10 ** 0.5, fm * 10 ** 0.5, y, 1e-5))
    assert every and npts == 1


def test_centred_difference_that_grows_as_the_size_shrinks_is_a_switch_at_the_trajectory():
    # a response odd in the step that goes as sqrt(h): both sides alike (no gap), the centred difference grows ~3x
    np, f = _one_sided()
    t = np.zeros((1, 1))
    y = np.full((1, 1), 1e-3)
    d = np.full((1, 1), 1e-2)
    every, npts, _ = f(t, d, d, d, y, 1e-4, (d * 10 ** 0.5, d * 10 ** 0.5, y, 1e-5, d * 10 ** 0.5))
    assert every and npts == 1


def test_steady_centred_difference_with_a_zero_tangent_still_fails():
    # a missed smooth derivative: the centred difference is the same at both sizes
    np, f = _one_sided()
    t = np.zeros((1, 1))
    y = np.full((1, 1), 1e-3)
    d = np.full((1, 1), 1e-2)
    every, _, _ = f(t, d, d, d, y, 1e-4, (d, d, y, 1e-5, d))
    assert not every


def test_a_pair_with_wrong_words_fails_though_its_ratio_off_the_switch_points_is_one():
    slot = _slot({"rel": 1e-16, "rel_pair": 1e-16}, dev=1e-9)
    slot["pairs_with_wrong_words"] = ["a -> b: the tangent differs from a smooth forward at 3 words in 3 columns"]
    bad = verdict({"slots": [slot]}, expected=ROWS_ONLY)
    assert bad == ["s: a -> b: the tangent differs from a smooth forward at 3 words in 3 columns"]


# -- the independent pair is judged beside the squares pair (engine audit P0, check.py:39) --------------------------
def test_the_squares_pair_alone_is_no_pass():
    bad = verdict({"slots": [_slot({"rel": 0.0})]}, expected=ROWS_ONLY)
    assert bad == ["s: dot (independent pair): no record"], bad


def test_a_skew_error_the_squares_pair_cannot_see_fails_on_the_independent_pair():
    # the audit's control on the 2,048 x 55 shape: lhs 281,600, rhs 0, squares pair 0
    dot = {"lhs": 281600.0, "rhs": 0.0, "rel": 0.0, "rel_pair": 1.0}
    assert verdict({"slots": [_slot(dot)]}, expected=ROWS_ONLY) == ["s: dot (independent pair) 1.00e+00"]


def test_a_nan_independent_pair_fails():
    assert verdict({"slots": [_slot({"rel": 0.0, "rel_pair": float("nan")})]}, expected=ROWS_ONLY)


def test_a_slot_with_inputs_and_outputs_and_no_dot_fails():
    row = dict(_slot({"note": "no active input or output"}), inputs=["a"], outputs=["b"])
    assert verdict({"slots": [row]}, expected=ROWS_ONLY) == ["s: no dot record"]
    row = _slot({})
    del row["tl_vs_fd_worst_dev"]
    assert "s: no TL vs FD record" in verdict({"slots": [row]}, expected=ROWS_ONLY)


# -- every advertised piece has its records (engine audit P0, columns.py:64 and 89) ---------------------------------
CLEAN = {"rel": 1e-16, "rel_pair": 1e-16}


def _row(slot, it=0):
    return {"slot": slot, "iteration": it, "tl_vs_fd_worst_dev": 1e-9, "dot": dict(CLEAN), "inputs": ["a"],
            "outputs": ["b"]}


def test_a_report_missing_expected_rows_fails_naming_each():
    expected = {"rows": [("a", 0), ("b", 1), ("b", 2), ("mp_tempo", 0)], "composed": True}
    rep = {"slots": [_row("a"), _row("b", 1)], "whole_step": "constructed"}
    bad = verdict(rep, expected=expected)
    assert [b.split(":")[0] for b in bad] == ["b it2", "mp_tempo it0", "composed step"], bad
    rep = {"slots": [_row("a"), _row("b", 1), _row("b", 2), _row("mp_tempo")],
           "whole_step_gates": {"dot": dict(CLEAN), "replay_differs": []}}
    assert not verdict(rep, expected=expected)
    rep["whole_step_gates"]["dot"] = {"rel": 0.0}
    assert verdict(rep, expected=expected) == ["composed step: dot (independent pair): no record"]
    rep["whole_step_gates"] = {"dot": dict(CLEAN), "replay_differs": ["x"]}
    assert verdict(rep, expected=expected) == ["composed step: the replayed forward differs in x"]


def test_the_installed_expectation_holds_both_phases_the_loop_and_the_composition():
    from woof.ad.gfs_v17 import step as S
    from woof.ad.gfs_v17.columns import expected_records
    from woof.core import gfs_group as G
    twins = S.registered_twins(check_pins=True)
    exp = expected_records()
    assert exp["composed"]
    rows = set(exp["rows"])
    assert {(s, it) for s, it in S.step_schedule(microphysics=True) if s in twins} == rows
    for s in G.MICROPHYSICS:              # phase two: a row each, when its twin is registered
        assert (s in twins) == ((s, 0) in rows), s
    have = set(S.coverage()["have"])
    for s in S.OUTSIDE_GROUP:              # advertised pieces outside the physics group: named, never passed
        assert (s in have) == (s in exp["not_gated"]), s


def test_a_report_with_every_row_deleted_fails():
    from woof.ad.gfs_v17.columns import expected_records
    exp = expected_records()
    bad = verdict({"slots": [], "whole_step": "constructed"})
    assert len(bad) == len(exp["rows"]) + 1, bad
    assert all("no gate record" in b for b in bad), bad


def test_a_phase_one_report_does_not_pass_the_door(monkeypatch, capsys):
    # the archived 2,048 x 55 report's shape: every phase-one row clean, its dot in the squares form only, no
    # phase-two row, no composition; the door printed PASS and exited 0
    from types import SimpleNamespace
    from woof.ad import cli
    from woof.ad.gfs_v17 import columns as C
    from woof.ad.gfs_v17 import step as S
    from woof.core import gfs_group as G
    twins = S.registered_twins(check_pins=True)
    rows = [dict(_row(s, it), dot={"rel": 1e-16}) for s, it in G.physics_schedule() if s in twins]
    monkeypatch.setattr(C, "run_columns", lambda *a, **k: {"columns": 2048, "slots": rows,
                                                           "whole_step": "constructed"})
    rc = cli._gfs_v17_door(SimpleNamespace(suite="gfs_v17", columns="pool.nc", json=None), "adjoint-test")
    out = capsys.readouterr().out
    assert rc == 1 and "PASS" not in out, out
    assert "independent pair" in out and "composed step: no gate record" in out, out
    for s in G.MICROPHYSICS:
        if s in twins:
            assert f"{s} it0: no gate record" in out, out


def test_a_complete_report_names_what_the_door_does_not_gate(monkeypatch, capsys):
    from types import SimpleNamespace
    from woof.ad import cli
    from woof.ad.gfs_v17 import columns as C
    exp = C.expected_records()
    rows = [_row(s, it) for s, it in exp["rows"]]
    monkeypatch.setattr(C, "run_columns", lambda *a, **k: {
        "columns": 2048, "slots": rows, "whole_step": "gated",
        "whole_step_gates": {"dot": dict(CLEAN), "replay_differs": []}})
    rc = cli._gfs_v17_door(SimpleNamespace(suite="gfs_v17", columns="pool.nc", json=None), "adjoint-test")
    out = capsys.readouterr().out
    if exp["not_gated"]:
        assert rc == 5 and "PASS on" not in out, out
        tail = out.split("NOT GATED by --columns, refused by name (never counted as passed): ")[1]
        for s, why in exp["not_gated"].items():
            assert f"{s} ({why})" in tail, out
    else:
        assert rc in (0, 5), out
