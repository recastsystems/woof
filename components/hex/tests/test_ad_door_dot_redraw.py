"""--dot-redraw: the whole-state dot judged on the window's measured rounding (woof.hex.dot_bar.judge_redraw).

The numbers are the runner's own window.json dots of the hrrrv5 12 km row's fresh recording of its own start
(15 steps, test directions 1 to 8), read at x-scale 1.0000001e-12 and at 3e-12 on a 96 GB compute capability 12.0 card.
"""
import argparse

import pytest

from woof.hex import ad_doors, dot_bar

# (seed, y_Mx, x_MTy) at the two sizes of one direction
FIRST = [(1, 12.000000008618551, 12.000000516593422), (2, 11.999999965780573, 12.000006129464381),
         (3, 12.000000001531339, 12.00000745210092), (4, 12.000000036695837, 12.000004406136332),
         (5, 12.000000021784711, 12.000000566848499), (6, 12.000000007834023, 12.000002151457112),
         (7, 12.00000000739064, 11.99999466676103), (8, 11.999999954973024, 12.000002585843683)]
SECOND = [(1, 11.999999951441382, 11.999992052922279), (2, 12.00000008046062, 12.00000140249467),
          (3, 12.00000004048511, 12.000000614064836), (4, 12.000000040395056, 12.00000143821975),
          (5, 12.000000017832683, 11.999989310604686), (6, 12.000000008622465, 12.000006530629193),
          (7, 12.000000006567047, 12.000005540778277), (8, 11.99999995996026, 12.000001613399517)]

TABLE = {"thresholds": {"self_dot_bar": {"default": "roundings", "each_within_roundings": 4,
                                         "drift": {"min_directions": 8, "standard_errors": 2},
                                         "strict": {"relative": 1e-07, "what": ""}}}}


def bar():
    return dot_bar.bar_of(TABLE, "roundings")


def readings(dots, spoil=lambda seed: 0.0):
    """Each direction's reading; spoil(seed) is a relative error put on the adjoint side, the same at both sizes (a
    wrong transpose is a property of the operator, not of the direction's size)."""
    return [dot_bar.roundings(a, b * (1.0 + spoil(s))) for s, a, b in dots]


def window(dots, spoil=lambda seed: 0.0):
    return {"self_dot": {"allocations": 12, "units": "fields"},
            "dots": [{"seed": s, "y_Mx": a, "x_MTy": b * (1.0 + spoil(s)), "rel_aligned": abs(b - a) / max(a, b)}
                     for s, a, b in dots]}


def test_the_fixed_bar_fails_this_exact_transpose():
    many = dot_bar.judge_many(readings(FIRST), bar())
    assert not many["pass"] and sum(1 for r in many["readings"] if abs(r) > 4) == 2


def test_the_redraw_verdict_passes_it_and_measures_its_rounding():
    r = dot_bar.judge_redraw(readings(FIRST), readings(SECOND), bar())
    assert r["judged"] and r["pass"], r["words"]
    assert 3.4 < r["sigma"] < 3.7          # 3.56 roundings of the dot: rounding of one reading of this window
    assert 0.9 < r["f"] < 1.2 and r["f_p"] > 0.3   # the directions do not keep their readings across sizes


def test_readings_far_below_one_rounding_are_not_a_kept_value():
    """An exact transpose read in double precision: every reading is about 1e-9 roundings and nearly the same at
    both sizes (a double sum's own error scales with the direction). That is not a transpose error the door can
    resolve: the kept-value test's unit is one rounding of the dot at least. A reading of 3 roundings kept at both
    sizes (inside the fixed bar of 4, one direction after the other of opposite sign, so no drift) still fails."""
    first = [1e-9 * s for s in (3, -2, 5, -7, 1, 4, -6, 2)]
    second = [x * 1.001 for x in first]
    r = dot_bar.judge_redraw(first, second, bar())
    assert r["judged"] and r["pass"] and r["no_kept_value"] and r["f"] < 1e-6, r["words"]
    kept = [3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0]
    first = [k + 0.1 * (-1) ** (i // 2) for i, k in enumerate(kept)]
    second = [k - 0.1 * (-1) ** (i // 2) for i, k in enumerate(kept)]
    r = dot_bar.judge_redraw(first, second, bar())
    assert r["judged"] and r["within_each"] and r["no_drift"] and not r["no_kept_value"] and not r["pass"], r["words"]


def test_a_transpose_spoiled_by_1e6_relative_still_fails():
    spoil = lambda seed: 1e-6   # about 8.4 roundings on every direction
    r = dot_bar.judge_redraw(readings(FIRST, spoil), readings(SECOND, spoil), bar())
    assert r["judged"] and not r["pass"] and not r["no_drift"], r["words"]
    assert not dot_bar.judge_many(readings(FIRST, spoil), bar())["pass"]


def test_a_transpose_spoiled_by_1e6_relative_with_the_sign_of_the_direction_still_fails():
    spoil = lambda seed: 1e-6 if seed % 2 else -1e-6   # no drift: only the kept value and the bar can see it
    r = dot_bar.judge_redraw(readings(FIRST, spoil), readings(SECOND, spoil), bar())
    assert r["judged"] and not r["pass"] and not r["no_kept_value"], r["words"]


@pytest.mark.parametrize("rel", [2e-6, -2e-6])
def test_one_direction_with_a_transpose_error_of_its_own_fails(rel):
    spoil = lambda seed: rel if seed == 3 else 0.0   # about 17 roundings on direction 3 alone
    r = dot_bar.judge_redraw(readings(FIRST, spoil), readings(SECOND, spoil), bar())
    assert r["judged"] and not r["pass"] and not r["each_pass"][2], r["words"]


def test_fewer_than_eight_directions_are_not_judged_and_not_a_pass():
    r = dot_bar.judge_redraw(readings(FIRST)[:4], readings(SECOND)[:4], bar())
    assert not r["judged"] and not r["pass"] and "needs 8" in r["why"]


def test_a_missing_second_reading_is_not_a_pass():
    second = readings(SECOND)
    second[5] = None
    r = dot_bar.judge_redraw(readings(FIRST), second, bar())
    assert not r["judged"] and not r["pass"]


def test_the_strict_setting_is_not_judged_by_redraw():
    r = dot_bar.judge_redraw(readings(FIRST), readings(SECOND), dot_bar.bar_of(TABLE, "strict"))
    assert not r["judged"] and not r["pass"]


def test_the_unit_never_falls_below_one_rounding_of_the_dot():
    first = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.2, -0.2]
    r = dot_bar.judge_redraw(first, [x + 0.01 for x in first], bar())
    assert r["each_limit"] == 4.0 and r["se"] == pytest.approx(1 / 4.0)


def test_f_upper_tail_matches_the_tables():
    assert dot_bar.f_upper_tail(6.18, 7, 8) == pytest.approx(0.01, abs=5e-4)    # F(7, 8) 1 per cent point
    assert dot_bar.f_upper_tail(3.50, 7, 8) == pytest.approx(0.05, abs=2e-3)    # 5 per cent point
    assert dot_bar.f_upper_tail(1.0, 31, 32) == pytest.approx(0.5, abs=0.01)


def test_the_door_judges_on_redraw_only_when_asked():
    plain = ad_doors.self_dot_check(window(FIRST), bar())
    assert not plain["pass"] and "redraw" not in plain["directions"]
    # These historical receipts have two sizes and no independent field reverses.
    both = ad_doors.self_dot_check(window(FIRST), bar(), redraw=window(SECOND))
    assert not both["pass"] and not both["directions"]["redraw"]["fields"]["pass"]


def test_the_door_refuses_a_second_window_of_other_directions():
    other = window(SECOND)
    other["dots"] = other["dots"][1:] + other["dots"][:1]
    check = ad_doors.self_dot_check(window(FIRST), bar(), redraw=other)
    assert not check["pass"] and not check["directions"]["redraw"]["judged"]


@pytest.mark.parametrize("words,msg", [({"dot_directions": 4}, "--dot-directions 8"),
                                       ({"dot_directions": None}, "--dot-directions 8"),
                                       ({"dot_directions": 8, "no_self_dot": True}, "--no-self-dot")])
def test_the_word_is_refused_before_any_card(words, msg):
    args = argparse.Namespace(**{"dot_redraw": True, "self_dot": False, "no_self_dot": False, "strict_from": None,
                                 "dot_directions": None, **words})
    with pytest.raises(ad_doors.AdDoorError, match=msg):
        ad_doors.refuse_strict_words(args)


def test_the_word_is_on_adjoint_test_and_off_by_default():
    parser = argparse.ArgumentParser()
    ad_doors.add_ad_parsers(parser.add_subparsers(dest="command"))
    assert parser.parse_args(["adjoint-test", "--out", "x"]).dot_redraw is False
    assert parser.parse_args(["adjoint-test", "--out", "x", "--dot-directions", "8", "--dot-redraw"]).dot_redraw


def test_three_sizes_need_one_strict_reverse_per_field(capsys):
    """A relative error on one end field is diluted by the other 31 in the mixed dot."""
    import numpy as np

    matrix = np.roll(np.eye(32, dtype=np.float32), 1, axis=0)
    fields = [[i, f"field_{i}"] for i in range(len(matrix))]
    seeds = list(range(1, 9))

    def simulate(xscale, spoil):
        dots = []
        parts = []
        for seed in seeds:
            sign = np.random.default_rng(seed).choice([-1, 1], size=32).astype(np.float32)
            x = np.float32(xscale) * sign
            y = matrix @ x
            w = np.reciprocal(y)
            def reverse(weight):
                weight = weight.copy()
                if spoil:
                    weight[7] *= np.float32(1.0 + 1e-6)
                return matrix.T @ weight

            lhs = np.dot(y.astype(float), w.astype(float))
            rhs = np.dot(x.astype(float), reverse(w).astype(float))
            dots.append({"seed": seed, "y_Mx": lhs, "x_MTy": rhs, "rel_aligned": abs(lhs-rhs)/max(lhs,rhs)})
            if seed == seeds[0]:
                for i in range(32):
                    v = np.zeros_like(w)
                    v[i] = w[i]
                    parts.append({"allocations": [i], "nonfinite": 0, "y_Mx": float(y[i]) * float(v[i]),
                                  "x_MTy": float(np.dot(x.astype(float), reverse(v).astype(float)))})
        return {"steps": 15, "args": {"x-scale": xscale, "stable-dir": "1"}, "seeds": seeds,
                "self_dot": {"allocations": 32, "units": "fields", "fields": fields}, "dots": dots,
                "self_split": parts}

    from types import SimpleNamespace
    table = ad_doors.load_table()
    table["doors"]["adjoint-test"]["self_dot"]["once_per_plan"] = {}
    for spoil in (False, True):
        calls = []
        def window(extra, *, sub, extra_env, **opts):
            calls.append(sub)
            scale = float(opts.get("replace_args", {}).get("--x-scale", 1.0))
            result = simulate(scale, spoil)
            if sub == "selfdot-redraw-0.7":
                assert extra_env["AD_DOT_SELF_SPLIT"] == "32"
            else:
                result.pop("self_split")
            return result

        ctx = SimpleNamespace(table=table, row={}, args=SimpleNamespace(dot_redraw=True, dot_directions=8),
                              door="adjoint-test", window=window, steps=15)
        check = ad_doors.strict_check_inner(ctx)
        assert calls == ["selfdot", "selfdot-redraw", "selfdot-redraw-0.7"]
        rd = check["directions"]["redraw"]
        assert rd["pass"] and rd["fields"]["pass"] is (not spoil)
        assert check["pass"] is (not spoil)
        if spoil:
            bad = rd["fields"]["fields"]["field_7"]
            assert 7.0 < bad["roundings"] < 10.0 and not bad["pass"]
            ad_doors.print_strict(check)
            stdout = capsys.readouterr().out
            assert "consistent with measured rounding" in stdout and "field field_7" in stdout
            print(stdout)


def test_absent_field_or_nonfinite_cannot_certify_the_redraw():
    doc = {"seeds": [1], "self_dot": {"units": "fields", "fields": [[0, "a"], [1, "b"]]},
           "self_split": [{"allocations": [0], "y_Mx": 1, "x_MTy": 1, "nonfinite": 0}]}
    assert not ad_doors.isolated_field_dots(doc, bar())["pass"]
    doc["self_split"].append({"allocations": [1], "y_Mx": 1, "x_MTy": 1, "nonfinite": 1})
    assert not ad_doors.isolated_field_dots(doc, bar())["pass"]


def test_third_size_of_the_30_step_direction_changes_its_diagnosis():
    # Signed dot units from the three 30-step window receipts, seed 8.
    readings = [-23.34, -18.14, 6.80]
    assert not dot_bar.resize_estimate(readings[:2], bar())["consistent"]
    assert dot_bar.resize_estimate(readings, bar())["consistent"]
    assert not dot_bar.resize_estimate([-30, -10, -5], bar())["consistent"]


def test_historical_redraw_receipt_can_still_be_printed(capsys):
    check = ad_doors.self_dot_check(window(FIRST), bar())
    check["directions"]["redraw"] = {"judged": True, "pass": True, "words": "two-size result"}
    ad_doors.print_strict(check)
    assert "historical two-size redraw: two-size result" in capsys.readouterr().out


def test_finite_totals_cannot_hide_a_nonfinite_reverse_word():
    w = window(FIRST)
    w["dots"][0]["reverse"] = [{"nonfinite": 1}]
    check = ad_doors.self_dot_check(w, bar(), redraw=window(SECOND), third=window(SECOND))
    assert not check["directions"]["redraw"]["judged"]


def test_one_field_error_can_hide_in_the_archived_twelve_field_mixed_dots():
    # Each active end field contributes one vote in these measured 12-field self dots.
    # Model a one-part-per-million error in the reverse of one vote, keeping the observed noise.
    def mixed(rows):
        return [dot_bar.roundings(lhs, rhs + 1e-6 * lhs / 12) for _, lhs, rhs in rows]

    assert dot_bar.judge_redraw(mixed(FIRST), mixed(SECOND), bar())["pass"]
    part = {"seeds": [1], "self_dot": {"units": "fields", "fields": [[i, str(i)] for i in range(12)]},
            "self_split": [{"allocations": [i], "y_Mx": 1.0, "x_MTy": 1.0 + (1e-6 if i == 7 else 0.0),
                            "nonfinite": 0} for i in range(12)]}
    guard = ad_doors.isolated_field_dots(part, bar())
    assert not guard["pass"] and not guard["fields"]["7"]["pass"]


def _opposed(rhs, seeds=range(1, 9)):
    """A window whose every direction reads lhs 1 against rhs: 3 per cent off when rhs is 1.03 or 0.97."""
    return {"self_dot": {"allocations": 2, "units": "fields", "fields": [[0, "a"], [1, "b"]]}, "steps": 15,
            "dots": [{"y_Mx": 1.0, "x_MTy": rhs, "rel_aligned": abs(rhs - 1.0), "seed": s} for s in seeds]}


def _fields_pass(steps=15):
    """Every named end field's own reverse on the first seed, each exact: the field condition is met."""
    return {"seeds": [1], "steps": steps,
            "self_dot": {"units": "fields", "fields": [[0, "a"], [1, "b"]]},
            "self_split": [{"allocations": [i], "y_Mx": 1.0, "x_MTy": 1.0, "nonfinite": 0} for i in range(2)]}


@pytest.mark.parametrize("first,second", [(1.03, 0.97), (0.97, 1.03)])
def test_a_transpose_wrong_by_3_per_cent_with_opposite_signs_at_two_sizes_fails(first, second):
    """8 directions 3 per cent wrong at one size and 3 per cent wrong the other way at the
    resized one. The fixed bar fails it; the redraw's measured spread is so wide that it calls the means consistent.
    The redraw is a diagnostic: the verdict stays the bar's, so this fails (it printed PASS on the tree before)."""
    plain = ad_doors.self_dot_check(_opposed(first), bar())
    assert not plain["pass"]
    check = ad_doors.self_dot_check(_opposed(first), bar(), redraw=_opposed(second))
    assert not check["pass"]


@pytest.mark.parametrize("sizes", [(1.03, 0.97, 1.0), (0.97, 1.03, 1.0), (1.03, 0.97, 0.97)])
def test_three_sizes_and_complete_field_reverses_never_pass_a_failed_bar(sizes):
    """Three sizes and every end field's reverse passing: the redraw diagnostic reads 'consistent', the bar fails, and
    the verdict is FAIL. Without this, the field reverses of the first seed were the only fixed-bar condition left."""
    a, b, c = (_opposed(r) for r in sizes)
    check = ad_doors.self_dot_check(a, bar(), redraw=b, third=c, field_doc=_fields_pass())
    rd = check["directions"]["redraw"]
    assert rd["fields"]["pass"] and rd["raw_pass"] is False
    assert not check["pass"]


def test_the_verdict_with_the_word_is_the_bar_and_the_fields(capsys):
    """A correct transpose inside the bar keeps its PASS with the word only when every field reverse passes too; the
    redraw's own reading is printed as a diagnostic and moves nothing."""
    def exact():
        w = window([(s, 12.0, 12.0) for s in range(1, 9)])
        w["self_dot"]["fields"] = [[0, "a"], [1, "b"]]
        return w

    ok = ad_doors.self_dot_check(exact(), bar(), redraw=exact(), third=exact(), field_doc=_fields_pass(None))
    assert ok["directions"]["redraw"]["raw_pass"] and ok["directions"]["redraw"]["fields"]["pass"]
    assert ok["pass"]
    no_fields = ad_doors.self_dot_check(exact(), bar(), redraw=exact(), third=exact())
    assert not no_fields["pass"]
    ad_doors.print_strict(ok)
    out = capsys.readouterr().out
    assert "diagnostic, not part of the verdict" in out and "inside, it clears nothing" in out


def test_a_redraw_outside_measured_rounding_fails_a_check_the_bar_passes():
    """Readings of +3 and -3 roundings, the same at every size: inside the bar of 4 and no drift, so the bar passes;
    the redraw reads the kept values (a transpose error keeps its reading) and fails the check."""
    def kept():
        w = window([(s, 1.0, 1.0) for s in range(1, 9)])
        w["self_dot"]["fields"] = [[0, "a"], [1, "b"]]
        for i, d in enumerate(w["dots"]):
            d["x_MTy"] = 1.0 + (3.0 if i % 2 == 0 else -3.0) * dot_bar.EPS32
        return w

    check = ad_doors.self_dot_check(kept(), bar(), redraw=kept(), third=kept(), field_doc=_fields_pass(None))
    rd = check["directions"]["redraw"]
    assert rd["raw_pass"] and rd["fields"]["pass"] and rd["judged"] and not rd["pass"]
    assert not check["pass"]


def test_readings_far_below_one_rounding_are_not_a_kept_value():
    """An exact transpose read in double precision: every reading is about 1e-9 roundings and nearly the same at
    both sizes. The kept-value test's unit is one rounding of the dot at least; a reading of 3 roundings kept at both
    sizes (inside the fixed bar of 4, opposite signs, so no drift) still fails."""
    first = [1e-9 * s for s in (3, -2, 5, -7, 1, 4, -6, 2)]
    second = [x * 1.001 for x in first]
    r = dot_bar.judge_redraw(first, second, bar())
    assert r["judged"] and r["pass"] and r["no_kept_value"] and r["f"] < 1e-6, r["words"]
    kept = [3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0]
    first = [k + 0.1 * (-1) ** (i // 2) for i, k in enumerate(kept)]
    second = [k - 0.1 * (-1) ** (i // 2) for i, k in enumerate(kept)]
    r = dot_bar.judge_redraw(first, second, bar())
    assert r["judged"] and r["within_each"] and r["no_drift"] and not r["no_kept_value"] and not r["pass"], r["words"]


def test_two_sizes_judge_on_the_pooled_spread_three_sizes_also_per_direction():
    """A right transpose whose readings pass 4 by rounding: at two sizes the pooled spread is the unit (one direction
    cannot be placed from two readings); at three sizes a direction whose own readings stay past the bar on one side
    is outside its rounding."""
    first = [5.0, -5.0, 1.0, -2.0, 0.5, 3.0, -4.5, 2.0]
    second = [4.5, 6.0, -2.0, 3.0, -4.0, -1.0, 4.5, -3.0]
    r = dot_bar.judge_redraw(first, second, bar())
    assert r["judged"] and r["pass"], r["words"]
    third = [5.5, -1.0, 1.5, -3.0, 3.5, -2.5, 0.5, 1.0]
    r3 = dot_bar.judge_redraw(first, second, bar(), third)
    assert r3["judged"] and not r3["pass"] and not r3["each_pass"][0], r3["words"]


@pytest.mark.parametrize("setting", ["roundings", "strict"])
@pytest.mark.parametrize("damage", ["missing dot", "nonfinite reverse", "invalid window"])
def test_a_passing_nominal_dot_requires_three_complete_redraw_windows(setting, damage):
    nominal = _opposed(1.0)
    second = _opposed(1.0)
    third = _opposed(1.0)
    selected = dot_bar.bar_of(TABLE, setting)
    fields = _fields_pass()
    assert ad_doors.self_dot_check(nominal, selected, redraw=second, third=third, field_doc=fields)["pass"]
    if damage == "missing dot":
        third["dots"][3]["x_MTy"] = None
    elif damage == "nonfinite reverse":
        second["dots"][3]["reverse"] = [{"nonfinite": 1}]
    else:
        second["door_validity"] = {"valid": False}
    result = ad_doors.self_dot_check(nominal, selected, redraw=second, third=third, field_doc=fields)
    assert not result["pass"]


def test_strict_redraw_judges_each_size_at_the_strict_bar():
    check = ad_doors.self_dot_check(_opposed(1.0), dot_bar.bar_of(TABLE, "strict"),
                                    redraw=_opposed(1.03), third=_opposed(1.0), field_doc=_fields_pass())
    assert not check["pass"]
