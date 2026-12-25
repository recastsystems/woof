"""The regional adjoint refuses what it does not differentiate, by name, before anything runs.

Breakage this prevents: a configuration outside the one supported suite (or a
case with sea ice) would run kernels with no adjoint, and the gradient would be
incomplete with nothing said.  Each is refused, naming the option or kernel,
and the doors print the refusal and exit 2.  WRF-exact mode is refused when
the recorder attaches, before any model step: otherwise the Python door ran
a whole forward first and stopped on the first kernel with no handler.  The
gate folder is made absolute, because the reference process runs elsewhere:
a relative --workdir named a folder that was not there.
"""
import dataclasses
import os
import subprocess
import sys

import pytest

from woof.ad.regional.cases import CASES, case_config
from woof.ad.regional.suite import SUITE, RefusedOption, check_config, check_state


def test_every_built_in_case_is_inside_the_suite():
    from woof.ad.regional.les import check_les_config, is_les
    for case in CASES.values():
        cfg = case_config(case, **dict(case.overrides))
        if case.les:
            assert is_les(cfg)
            check_les_config(cfg)          # the large-eddy rows are judged by their own suite
        else:
            check_config(cfg)


@pytest.mark.parametrize("option,value", [
    ("mp_physics", 6), ("bl_pbl_physics", 2), ("sf_sfclay_physics", 2), ("sf_surface_physics", 4),
    ("cu_physics", 1), ("km_opt", 2), ("diff_6th_opt", 1), ("ra_lw_physics", 1), ("moist_adv_opt", 0),
    # Same kernel names, another flux compiled in: the transpose is the fifth order's, so the gradient was wrong unsaid.
    ("scalar_adv_opt", 3), ("scalar_adv_opt", 4), ("momentum_adv_opt", 3), ("h_mom_adv_order", 3), ("h_sca_adv_order", 3),
])
def test_an_option_outside_the_suite_is_refused_by_name(option, value):
    cfg = dataclasses.replace(case_config(CASES["storm32"]), **{option: value})
    with pytest.raises(RefusedOption, match=option):
        check_config(cfg)


def test_the_suite_table_names_every_option_it_allows():
    assert SUITE["mp_physics"][0] == (8,)
    assert SUITE["diff_6th_opt"][0] == (0, 2)
    assert SUITE["cu_physics"][0] == (0,)


def test_sea_ice_is_refused():
    np = pytest.importorskip("numpy")

    class Physics:
        fields = {"xice": np.array([[0.0, 0.8]], dtype=np.float32)}

    class State:
        physics = Physics()

    with pytest.raises(RefusedOption, match="sea ice"):
        check_state(State())
    State.physics.fields = {"xice": np.zeros((2, 2), dtype=np.float32)}
    check_state(State())


def test_the_door_refuses_an_unknown_case_in_one_line():
    proc = subprocess.run([sys.executable, "-m", "woof", "adjoint-test", "no-such-case"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 2
    assert "no built-in case 'no-such-case'" in proc.stdout
    assert "Traceback" not in proc.stderr


def test_wrf_exact_mode_is_refused_by_name_when_the_recorder_attaches():
    code = "\n".join(["from woof.ad import regional",
                      "try:",
                      "    regional.attach()",
                      "except regional.RefusedKernel as exc:",
                      "    print('refused:', exc)"])
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "GPUWM_WRF_EXACT": "1"})
    assert "refused: GPUWM_WRF_EXACT=1 is set" in proc.stdout, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr


def test_a_relative_gate_folder_is_made_absolute(tmp_path, monkeypatch):
    from woof.ad.regional.gates import work_folder
    monkeypatch.chdir(tmp_path)
    work = work_folder("small/work")
    assert work.is_absolute() and work.is_dir()
    assert work == (tmp_path / "small" / "work").resolve()


def test_the_sensitivity_door_reads_its_measure():
    from woof.ad.regional.door import parse_measure
    field, box = parse_measure("thp:5-12,10-22,0-3", (35, 32, 32))
    assert field == "thp" and box == (slice(5, 13), slice(10, 23), slice(0, 4))
    assert parse_measure("u", (35, 32, 33)) == ("u", (slice(None),) * 3)
    with pytest.raises(ValueError):
        parse_measure("thp:5-40,0-1,0-1", (35, 32, 32))


def test_the_held_limiter_is_refused_unless_microphysics_is_held_too():
    # 171: held alone, the limiter leaves a tangent in cells the forward empties and Thompson's exact derivative
    # multiplies it without bound (storm32, 60 steps: 3.7e33 in qi where the exact gradient is at most 6.5e2)
    from woof.ad.regional import door, session, suite
    for held in (("limiters",), ("pbl_top", "limiters"), ("limiters", "radiation")):
        with pytest.raises(RefusedOption, match="needs microphysics='held' as well"):
            suite.refuse_held_limiter_alone(held)
    for held in ((), None, ("pbl_top",), ("limiters", "microphysics"), tuple(suite.HELD_SWITCHES)):
        suite.refuse_held_limiter_alone(held)
    # the message points to the exact limiter, never to holding microphysics: over the same 60 steps of storm32
    # the exact gradient held to 0.98 and one with microphysics held read 0.02
    with pytest.raises(RefusedOption) as refused:
        suite.refuse_held_limiter_alone(("limiters",))
    words = str(refused.value)
    assert "Keep the limiter exact (the default)" in words and "0.98" in words
    assert "hold microphysics too" not in words and "--held limiters,microphysics" not in words
    with pytest.raises(RefusedOption, match="needs microphysics='held' as well"):
        session.Adjoint(None, None, limiters="held", precision="f64")   # named: the default asks the card
    with pytest.raises(RefusedOption, match="needs microphysics='held' as well"):   # before the case is built
        door.sensitivity("no-such-case", 2, "thp", held=("pbl_top", "limiters"))


def test_a_window_that_calls_radiation_and_then_holds_it_runs_like_any_other():
    # 235: the php derivative's few per cent from the finite difference, for which such a window ran with a log
    # line or was refused, reads the same with radiation called every step (storm32-radstep: 0.979, 0.968, 0.945
    # over 2 steps, 0.850, 0.906, 0.923 over 6; docs/adjoint.md, "Held radiation"): the refusal is gone
    from woof.ad.regional import session, suite
    assert suite.held_radiation_steps([True, False, False, True, False]) == [1, 2, 4]
    for ok in ([True], [False] * 6, [True] * 6, [False, False, True], []):
        assert suite.held_radiation_steps(ok) == []
    assert suite.refuse_held_radiation([True, False]) is None  # 3.0.19's name; it refuses nothing now
    with pytest.raises(ValueError, match="removed in 3.1"):
        session.Adjoint(None, None, held_radiation="refuse", precision="f64")


def test_graupel_is_not_refused_and_g3_names_the_fields_the_float32_engine_did_not_move():
    # The storm200 graupel direction read a steady 1.039 / 1.022 against finite differences of the engine:
    # the graupel field itself agrees (1.0000), and every other field's finite difference is exactly zero
    # because a trace of graupel adds less than one unit in the last place to the float32 total water the
    # dynamics read (docs/adjoint.md, "Real map-projected domains"). Not a term: graupel is seeded and
    # reported like any field, and G3 lists the fields the engine did not move instead of hiding them.
    import inspect
    from woof.ad.regional import gates, session, suite
    assert not hasattr(suite, "refuse_graupel_seed") and not hasattr(suite, "GRAUPEL")
    assert "graupel" not in inspect.signature(session.Adjoint.__init__).parameters
    j0 = {"qg": 1.0, "w": 2.0, "u": 3.0}
    rows = [{"J_plus_fields": {"qg": 1.0 + e, "w": 2.0, "u": 3.0 + (e if e > 0.5 else 0.0)},
             "J_minus_fields": {"qg": 1.0 - e, "w": 2.0, "u": 3.0}} for e in (1.0, 0.1)]
    fd = {"J0_fields": j0, "rows": rows}
    assert gates.fields_not_moved(fd, ("qg", "w", "u")) == ["w"]
    assert gates.fields_not_moved({"rows": rows}, ("w",)) == []   # an older receipt has no per-field shares


def test_the_stop_names_the_kernel_and_what_brought_it_in():
    from woof.ad.regional.suite import kernel_feature, no_handler_message
    assert "map factors other than 1" in kernel_feature("advance_w_phi_msf")
    assert "map factors other than 1" in kernel_feature("some_future_kernel_msf")
    assert "sea ice" in kernel_feature("ice_precipitation")
    msg = no_handler_message("acoustic", "advance_mu_th_msf", "tangent-linear")
    assert "acoustic::advance_mu_th_msf" in msg and "tangent-linear" in msg and "stops" in msg
    assert "outside the supported suite" in no_handler_message("x", "unknown_kernel")


def test_the_radiation_pair_is_read_as_the_run_reads_it():
    # the WRF-input door writes ra_lw_physics = ra_sw_physics = -1 with ra_physics = 4 (RTE+RRTMGP on
    # both streams); the HRRR 3 km cases were refused as "ra_lw_physics=-1" before this
    from woof.ad.regional.suite import option_value
    base = case_config(CASES["storm32"])
    door = dataclasses.replace(base, ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1)
    assert option_value(door, "ra_lw_physics") == 4 and option_value(door, "ra_sw_physics") == 4
    check_config(door)
    with pytest.raises(RefusedOption, match="ra_lw_physics"):
        check_config(dataclasses.replace(base, ra_physics=1, ra_lw_physics=-1, ra_sw_physics=-1))


def _fd_rows(ratio_at, sizes, still=None):
    """Synthetic masked finite-difference rows: central/derivative = ratio_at(size), derivative 1 per unit size."""
    rows = []
    for k, e in enumerate(sizes):
        r = ratio_at(e)
        s = (still or {}).get(k, 0)
        rows.append({"size": e, "J_plus": r * e, "J_minus": -r * e, "lin_plus": e, "lin_minus": -e,
                     "switching_columns_plus": s, "switching_columns_minus": 0})
    return {"rows": rows, "weighted_terms_l2": 1e-3, "J0": 0.0}


def test_the_one_step_gate_judges_on_clean_columns_by_the_release_rule():
    """Breakage this prevents: a one-step G3 that passes a steady wrong fraction, fails on switching or noise
    instead of saying "not judged", or passes a direction with too few clean columns."""
    from woof.ad.regional import gates
    sizes = [10.0 ** (-k / 2.0) for k in range(2, 9)]
    ok = gates.judge_clean(_fd_rows(lambda e: 1.0 + 0.005, sizes), clean_perturbed_columns=500, columns=2304)
    assert ok["outcome"] == "pass", ok
    wrong = gates.judge_clean(_fd_rows(lambda e: 1.039, sizes), clean_perturbed_columns=500, columns=2304,
                              refused="graupel")
    assert wrong["outcome"] == "fail" and "+3.9%" in wrong["reason"] and wrong["refused_by_name"] == "graupel"
    few = gates.judge_clean(_fd_rows(lambda e: 1.0, sizes), clean_perturbed_columns=10, columns=2304)
    assert few["outcome"] == "not judged" and "clean perturbed columns" in few["reason"]
    # a column still switching at every other size leaves no three resolved sizes in a row: not judged
    still = gates.judge_clean(_fd_rows(lambda e: 1.0, sizes, {1: 3, 3: 2, 5: 1}), clean_perturbed_columns=500,
                              columns=2304)
    assert still["outcome"] == "not judged", still
    # resolved but neither within 2 % nor steady: not a pass
    rough = gates.judge_clean(_fd_rows(lambda e: 1.0 + 3.0 * e, sizes), clean_perturbed_columns=500, columns=2304)
    assert rough["outcome"] != "pass" or rough["window"][0] <= 10 ** -2.0 + 1e-12, rough


def test_the_one_step_rule_counts_the_filter_limiter_on_regional_cases():
    """Breakage this prevents: on storm48calm-real (3.0.8 packet, RTX PRO 6000, 30 Nov) the white v direction read
    0.973, 0.964, 0.971 at sizes 0.316 to 0.0316 on clean columns (one-sided parting 0.020, 0.018, 0.050) and the
    gate failed it as a wrong term.  The monotonic 6th-order filter's tangent-linear for v agrees with the engine's
    kernel to 1.5e-6 where its limiter decides as at the window start, and a white v step of 1e-3 of v's spread
    flips that limiter on 98,768 faces: a kink of the forward, which the regional rule did not count."""
    from woof.ad.regional import gates
    filtered = case_config(CASES["storm32"])                     # diff_6th_opt=2, not a large-eddy case
    assert int(filtered.diff_6th_opt) == 2 and gates.limiter_switches(filtered)
    off = CASES["storm32-diff6off"]
    assert not gates.limiter_switches(case_config(off, **dict(off.overrides)))
    # the receipt's rows at cap 0.316 (J differences and linear terms on the clean columns)
    sizes = [10 ** -0.5, 0.1, 10 ** -1.5]
    dj, lin, part = [-30.588, -9.585, -3.055], [-31.448, -9.9439, -3.1449], [0.0203, 0.0184, 0.0503]
    rows = [{"size": e, "J_plus": d / 2 + p * abs(d) / 2, "J_minus": -d / 2 + p * abs(d) / 2,
             "lin_plus": q / 2, "lin_minus": -q / 2, "switching_columns_plus": 0, "switching_columns_minus": 0}
            for e, d, q, p in zip(sizes, dj, lin, part)]
    res = gates.judge_clean({"rows": rows, "weighted_terms_l2": 1.0, "J0": 0.0}, clean_perturbed_columns=1601,
                            columns=2304)
    assert res["outcome"] == "fail" and "-3.1%" in res["reason"], res
    judged = gates.clean_limiter_kink(res, [40, 40, 40])
    assert judged["outcome"] == "not judged" and "limiter" in judged["reason"], judged
    assert gates.clean_limiter_kink(res, [40, 0, 40])["outcome"] == "fail"     # a resolved size free of flips


def test_the_floor_counts_only_the_elements_the_engine_moved_and_wide_caps_run_only_what_is_left():
    """Breakage this prevents: a one-field direction whose response touches few elements read "not judged"
    against the float32 floor of the whole 18-field measure (storm48calm-real: qr agreed to 0.4 % at 0.2 x
    that floor), and a direction below float32 resolution at size 0.1 was never tried at 0.316 or 1.  A
    receipt without the moved count is judged exactly as before; a wide cap never re-runs a judged direction."""
    from woof.ad.regional import gates
    sizes = [10.0 ** (-k / 2.0) for k in range(2, 9)]
    small = _fd_rows(lambda e: 1.0 + 0.003, sizes)
    for r in small["rows"]:            # the response is 1e-8 x the size; the whole measure's floor is 9.5e-10 ...
        for k in ("J_plus", "J_minus", "lin_plus", "lin_minus"):
            r[k] *= 1e-8
    before = gates.judge_clean(small, clean_perturbed_columns=500, columns=2304)
    assert before["outcome"] == "not judged" and before["floors"] == [before["floor"]] * len(sizes)
    for r in small["rows"]:            # ... and the elements it moved carry 1e-3 of the measure
        r["moved_terms_l2"] = 1e-3 * small["weighted_terms_l2"]
    after = gates.judge_clean(small, clean_perturbed_columns=500, columns=2304)
    assert after["outcome"] == "pass" and max(after["floors"]) < before["floor"], after
    for r in small["rows"]:            # nothing moved: J+ == J- exactly, never resolved however low the floor
        r["J_plus"] = r["J_minus"] = 0.0
        r["moved_terms_l2"] = 0.0
    assert gates.judge_clean(small, clean_perturbed_columns=500, columns=2304)["outcome"] == "not judged"
    # the judged verdicts of an older receipt are unchanged (no moved count: the whole measure's floor)
    ok = gates.judge_clean(_fd_rows(lambda e: 1.005, sizes), clean_perturbed_columns=500, columns=2304)
    assert ok["outcome"] == "pass" and ok["window"] == [sizes[0], sizes[-1]]
    assert gates.WIDE_CAPS == (1.0, 10.0 ** -0.5) and not set(gates.WIDE_CAPS) & set(gates.CLEAN_CAPS)
    nj = {"outcome": "not judged", "clean_perturbed_columns": 400}
    out = {"a": {"by_cap": {"0.1": {"outcome": "pass", "clean_perturbed_columns": 400}, "0.0316": nj}},
           "b": {"by_cap": {"0.1": nj, "0.0316": nj}},
           "c": {"by_cap": {"0.1": {**nj, "clean_perturbed_columns": 0}, "0.0316": nj}},
           "d": {"by_cap": {"0.1": nj, "0.0316": {"outcome": "fail", "clean_perturbed_columns": 400}}}}
    assert gates.wide_cap_directions(out) == ("b",)


def test_the_gate_directions_expand_per_field_in_both_patterns():
    from woof.ad.regional import gates
    d = gates.expand_directions(gates.DEFAULT_DIRECTIONS)
    assert d[:3] == ("white-all", "white-dyn", "smooth-dyn")
    assert "field:u" in d and "field:u:smooth" in d and "field:sh2o" not in d and len(d) == 3 + 2 * 17
    assert gates.direction_spec("field:smois:smooth") == (("smois", "sh2o"), gates.FIELDS, "smooth")


def test_a_switching_column_and_its_halo_are_set_aside_on_every_grid():
    import numpy as np
    from woof.ad.regional import gates
    sw = np.zeros((12, 10), dtype=bool)
    sw[6, 5] = True
    clean = ~gates._dilate(sw, gates.HALO)
    assert int((~clean).sum()) == 49 and clean[6, 1] and not clean[6, 2]
    u = gates._on_grid(clean, (4, 12, 11))
    assert u.shape == (4, 12, 11) and not u[0, 6, 5] and u[0, 6, 1] and not u[0, 6, 2]


def test_a_real_case_folder_is_found_or_named(tmp_path, monkeypatch):
    from woof.ad.regional import cases
    monkeypatch.setenv(cases.REAL_CASES_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="woof.ad.regional.realcase storm48"):
        cases.real_case_folder("storm48", make=False)
    (tmp_path / "storm48").mkdir()
    for f in ("wrfinput_d01", "wrfbdy_d01", "namelist.input"):
        (tmp_path / "storm48" / f).write_bytes(b"x")
    assert cases.real_case_folder("storm48") == tmp_path / "storm48"


@pytest.mark.parametrize("option,value,why", [
    ("mp_physics", 900, r"no derivative of TEMPO.*inner sub-steps.*semi-Lagrangian"),
    ("bl_pbl_physics", 901, r"SA-TKE-EDMF has no whole-step adjoint"),
    ("cu_physics", 94, r"GFS SAS cumulus scheme has no adjoint"),
])
def test_a_scheme_with_no_derivative_is_refused_with_the_reason(option, value, why):
    """THE BREAKAGE THIS PREVENTS: TEMPO's forward moved (inner sub-steps by default above 150 s, semi-Lagrangian
    sedimentation) and the GFS v17 port brings SA-TKE-EDMF and SAS-family choices; the refusal must say that no
    derivative of them exists, not only which value is supported."""
    cfg = dataclasses.replace(case_config(CASES["storm32"]), **{option: value})
    with pytest.raises(RefusedOption, match=rf"{option}={value}.*{why}"):
        check_config(cfg)


def test_the_tempo_refusal_states_the_defaults_the_engine_has():
    """THE BREAKAGE THIS PREVENTS: the refusal said TEMPO's inner sub-steps are "on by default for a step over
    150 s".  The engine's default is one explicit TEMPO call per model step (tempo_inner_seconds 0,
    tempo_sedi_semi -1), so the message described a default no run has; and it said the engine holds no TEMPO
    adjoint at all, while the gfs_v17 twins carry one for GFS v17's form.  The reason is read against the
    engine's own defaults, so a later change of either moves this test."""
    import dataclasses
    from woof.ad.regional.suite import NO_DERIVATIVE
    from woof.config import RunConfig
    from woof.core.tempo_substep import sedi_semi_flag, substep_count
    defaults = {f.name: f.default for f in dataclasses.fields(RunConfig)}
    inner_off = defaults["tempo_inner_seconds"] == 0.0 and substep_count(600.0) == 1
    semi_off = defaults["tempo_sedi_semi"] == -1 and sedi_semi_flag(600.0) == 0
    why = NO_DERIVATIVE[("mp_physics", 900)]
    assert ("tempo_inner_seconds, off unless set" in why) == inner_off
    assert ("tempo_sedi_semi, off unless set" in why) == semi_off
    assert "on by default" not in why
    assert "no adjoint in the engine" not in why


def test_no_choice_with_a_stated_missing_derivative_is_inside_the_suite():
    from woof.ad.regional.suite import NO_DERIVATIVE
    for (option, value) in NO_DERIVATIVE:
        assert value not in SUITE[option][0], (option, value)


class _WithWord:
    """A RunConfig seen with one more word (the GFS v17 words exist only on the port's branches)."""

    def __init__(self, cfg, **extra):
        self._cfg, self._extra = cfg, extra

    def __getattr__(self, name):
        return self._extra[name] if name in self._extra else getattr(self._cfg, name)


@pytest.mark.parametrize("word,value", [("gfs_surface", "gfs_v17"), ("oz_phys_2015", True), ("h2o_phys", True),
                                        ("physics_order", "gfs_v17"), ("physics_order", "gfs_v17_group"),
                                        ("shcu_physics", 6)])
def test_a_gfs_v17_word_is_refused_before_anything_runs(word, value):
    from woof.ad.regional.suite import gfs_v17_covered_words, refuse_gfs_v17_words
    cfg = _WithWord(case_config(CASES["storm32"]), **{word: value})
    covered = gfs_v17_covered_words()
    if word in covered or f"{word}={value}" in covered:
        with pytest.raises(RefusedOption, match=rf"{word}=.*gfs_v17 adjoint door"):
            check_config(cfg)
        refuse_gfs_v17_words(cfg, allow_covered_gfs_v17=True)
    else:
        with pytest.raises(RefusedOption, match=rf"{word}=.*has no adjoint"):
            check_config(cfg)


@pytest.mark.parametrize("word", ["gfs_surface", "oz_phys_2015", "h2o_phys", "physics_order"])
def test_a_gfs_v17_word_at_its_off_value_passes(word):
    from woof.ad.regional.suite import GFS_V17_WORDS
    check_config(_WithWord(case_config(CASES["storm32"]), **{word: GFS_V17_WORDS[word][0]}))


@pytest.mark.parametrize("word,value", [("physics_order", "gfs_v17"), ("physics_order", "gfs_v17_group"),
                                        ("shcu_physics", 6), ("oz_phys_2015", True)])
def test_a_gfs_v17_word_is_refused_by_the_large_eddy_door_too(word, value):
    """THE BREAKAGE THIS PREVENTS: the large-eddy suite checks its own table only; a GFS v17 word passed it and ran
    kernels with no adjoint."""
    from woof.ad.regional.les import check_les_config
    from woof.ad.regional.suite import gfs_v17_covered_words
    cfg = _WithWord(case_config(CASES["storm32"]), km_opt=2, **{word: value})
    covered = gfs_v17_covered_words()
    pat = rf"{word}=.*gfs_v17 adjoint door" if (word in covered or f"{word}={value}" in covered) else rf"{word}=.*has no adjoint"
    with pytest.raises(RefusedOption, match=pat):
        check_les_config(cfg)


def test_the_reference_process_runs_the_arithmetic_the_adjoint_differentiates(monkeypatch, tmp_path):
    """Breakage this prevents: 3.0.13 turned five fast forms on by default in fast numerics and keeps the
    ordinary kernels while the adjoint is attached, so a reference process with the defaults on ran other
    arithmetic than the recorded forward: the PyTorch check door's G1 ended 334,420 bytes differing on
    storm32-radstep (verdict FAIL) and G3 differenced another forward than the gradient's."""
    from woof.ad.regional import gates as RG
    from woof.core import regional_speed

    for name in (*regional_speed.FAST_DEFAULT_ENVS, regional_speed.FAST_DEFAULTS_ENV, regional_speed.ALL_FAST_ENV,
                 "GPUWM_NUMERICS", "GPUWM_WRF_EXACT", "GPUWM_FWD_SPEED"):
        monkeypatch.delenv(name, raising=False)
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)            # an earlier test may have fixed this process strict
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")  # a process inside ArWen's doors (arwen_door_scope)
    assert regional_speed.fast_defaults_active()            # takes the fast defaults
    seen = {}

    def run(cmd, **kw):
        seen.update(kw["env"])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(RG.subprocess, "run", run)
    monkeypatch.setitem(sys.modules, "cupy", None)          # no card here: the pool release is skipped
    RG._reference(sys.executable, ["forward", "storm32", "1", str(tmp_path / "f.npz")], print)
    assert seen[regional_speed.FAST_DEFAULTS_ENV] == "0"
    assert not regional_speed.fast_defaults_active(seen)
    monkeypatch.setattr(os, "environ", dict(seen))
    assert all(regional_speed.requested_by(e) is None for e in regional_speed.FAST_DEFAULT_ENVS)
