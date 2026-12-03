# SPDX-License-Identifier: Apache-2.0
"""The adjoint doors refuse a suite with no derivative by name AND with the reason, before any card or asset; gfs_v17
is not one of them: its four doors run the coupled step's window (woof.hex.ad.gfs_v17_door).

THE BREAKAGE THIS PREVENTS: the ArWen-route column suites (whose engine TEMPO sub-cycles a long step by default and may
take semi-Lagrangian sedimentation) have no tangent-linear or adjoint; the old refusal said only which suites the table
makes rows for, and nothing said that the taped TEMPO image is of another forward. gfs_v17 was refused at every door
while the engine's twins covered its whole step, and a row with backend gfs_v17_coupled was made that no door ran.
"""
from __future__ import annotations

import argparse
import re

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad import gfs_v17_door as g
from woof.hex.ad import rows

MESH = {"mesh": "x1.40962", "grid": None, "oro": None}

#: A step with some twins missing, one of them on a stale pin (the shape the engine's coverage returns).
PARTIAL = {"have": ["dynamics", "get_prs_fv3"], "missing": ["sfc_nst_pre", "sfc_nst", "sfc_nst_post", "mp_tempo"],
           "stale": {"mp_tempo": ["file:core/gfs_v17_host.py"]},
           "missing_reason": {"sfc_nst_pre": "no derivative twin", "sfc_nst": "no derivative twin",
                              "sfc_nst_post": "no derivative twin", "mp_tempo": "forward pin stale"}}
#: What a user may read in a gfs_v17 refusal: each missing slot by its scheme's name with one of two reasons.
SLOT_ITEM = re.compile(r"[A-Za-z][A-Za-z0-9_]* \((no derivative twin|forward pin stale)\)")
#: Shapes of build or development labels that must never reach the refusal: a colon-prefixed label, a word chained
#: by two or more hyphens, the word lane, a pinned file.
NOT_PUBLIC = re.compile(r"\b[a-z]+:[a-z][a-z-]*\b|\b[a-z0-9]+(?:-[a-z0-9]+){2,}\b|\blanes?\b|file:", re.I)


def _engine_refusal_text():
    return pytest.importorskip("woof.ad.gfs_v17.step", reason="the installed engine has no woof.ad.gfs_v17")


def _public(msg):
    hits = [m.group(0) for m in NOT_PUBLIC.finditer(msg) if m.group(0) not in ("--suite", "--columns")]
    assert not hits, f"build labels in the refusal {hits}: {msg}"


def test_gfs_v17_is_refused_with_its_reason(monkeypatch):
    _engine_refusal_text()
    monkeypatch.setattr(rows, "gfs_v17_coverage", lambda: PARTIAL)
    with pytest.raises(rows.AdRowError, match=r"--suite 'gfs_v17': no derivative: GFS v17 physics .*NSST"):
        rows.make_row(d.load_table(), "gfs_v17", MESH)


@pytest.mark.parametrize("suite", ["tempo_edmf", "arwen_mpas_column", "rrfs_v2_tempo_candidate"])
def test_a_column_suite_is_refused_naming_its_tempo(suite):
    with pytest.raises(rows.AdRowError, match=rf"--suite '{suite}': no derivative: a WOOF-ArWen-route column suite.*TEMPO"):
        rows.make_row(d.load_table(), suite, MESH)


def test_an_mpas_suite_without_rows_is_refused_naming_hrrrv5():
    with pytest.raises(rows.AdRowError, match=r"no derivative: MPAS-A suite mesoscale_reference .*hrrrv5"):
        rows.make_row(d.load_table(), "mesoscale_reference", MESH)


def test_an_unknown_suite_keeps_the_plain_refusal():
    with pytest.raises(rows.AdRowError, match=r"--suite 'nope': the table makes rows for hrrrv5"):
        rows.make_row(d.load_table(), "nope", MESH)


def test_a_suite_given_derivative_rows_leaves_the_refusal_table():
    from woof.hex.physics_suites import suite_names
    made = set(d.load_table()["suites"])
    assert not made & set(rows.NO_DERIVATIVE_SUITES)
    assert not made & set(suite_names())


def test_gfs_v17_without_the_engine_package_names_the_package(monkeypatch):
    monkeypatch.setattr(rows, "gfs_v17_coverage", lambda: None)
    with pytest.raises(rows.AdRowError, match=r"woof.ad.gfs_v17.*--suite gfs_v17 --mesh MESH --init INIT"):
        rows.make_row(d.load_table(), "gfs_v17", MESH)


def test_gfs_v17_with_a_missing_twin_names_it(monkeypatch):
    monkeypatch.setattr(rows, "gfs_v17_coverage", lambda: {"have": ["dynamics"], "missing": ["sfc_nst"],
                                                           "missing_reason": {}, "stale": {}})
    pytest.importorskip("woof.ad.gfs_v17.step")
    with pytest.raises(rows.AdRowError) as e:
        rows.make_row(d.load_table(), "gfs_v17", MESH)
    assert "sfc_nst (no derivative twin)" in str(e.value) and "ad:" not in str(e.value)


def test_gfs_v17_row_names_its_window_door_and_reads_like_any_row(monkeypatch):
    monkeypatch.setattr(rows, "gfs_v17_coverage", lambda: {"have": ["dynamics", "get_prs_fv3"], "missing": [],
                                                           "missing_reason": {}, "stale": {}})
    name, row = rows.make_row(d.load_table(), "gfs_v17", MESH)
    assert name == "gfs_v17-x1.40962" and row["backend"] == "gfs_v17_coupled"
    assert row["generated"] == {"suite": "gfs_v17", "backend": "gfs_v17_coupled", "door": "hexcore.ad.gfs_v17_door"}
    # the readers of "generated" (the class floor) take it without crashing (it was True: AttributeError)
    assert rows.class_floor_mib(d.load_table(), row) is None
    assert rows.with_class_floor(d.load_table(), row) == row


def test_gfs_v17_refusal_names_slots_and_reasons_only(monkeypatch):
    _engine_refusal_text()
    monkeypatch.setattr(rows, "gfs_v17_coverage", lambda: PARTIAL)
    with pytest.raises(rows.AdRowError) as e:
        rows.make_row(d.load_table(), "gfs_v17", MESH)
    msg = str(e.value)
    assert "cover 2 of 6 pieces of the step (dynamics, get_prs_fv3)" in msg, msg
    listed = msg.split("no derivative yet for: ", 1)[1].split(" (NSST is ", 1)[0]
    items = listed.split(", ")
    assert items == ["sfc_nst_pre (no derivative twin)", "sfc_nst (no derivative twin)",
                     "sfc_nst_post (no derivative twin)", "mp_tempo (forward pin stale)"], items
    assert all(SLOT_ITEM.fullmatch(item) for item in items), items
    _public(msg)


def test_gfs_v17_refusal_with_the_installed_engine_is_public():
    cov = rows.gfs_v17_coverage()
    if cov is None:
        pytest.skip("the installed engine has no woof.ad.gfs_v17")
    reason = rows.no_derivative_reason("gfs_v17")
    if not cov["missing"]:
        # every piece covered: no refusal; the four doors run the coupled step's window
        assert reason is None
        return
    assert f"cover {len(cov['have'])} of {len(cov['have']) + len(cov['missing'])} pieces" in reason
    for slot in cov["missing"]:
        assert f"{slot} (no derivative twin)" in reason or f"{slot} (forward pin stale)" in reason
    _public(reason)


def test_gfs_v17_static_refusal_is_public(monkeypatch):
    monkeypatch.setattr(rows, "gfs_v17_coverage", lambda: None)
    reason = rows.no_derivative_reason("gfs_v17")
    assert reason == rows.NO_DERIVATIVE_SUITES["gfs_v17"]
    _public(reason)


def _parse(argv):
    p = argparse.ArgumentParser()
    d.add_ad_parsers(p.add_subparsers(dest="command"))
    return p.parse_args(argv)


@pytest.mark.parametrize("door,runner", [("tangent", "run_tangent"), ("adjoint-test", "run_adjoint_test"),
                                         ("sensitivity", "run_sensitivity"), ("param-grad", "run_param_grad")])
def test_every_door_runs_gfs_v17_in_its_window(door, runner, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(g, "run", lambda name, args: seen.append((name, args.suite, args.mesh)) or 0)
    monkeypatch.setattr(d, "Context", lambda *a, **k: pytest.fail("the plan route's Context ran for gfs_v17"))
    args = _parse([door, "--suite", "gfs_v17", "--mesh", "x1.40962", "--init", str(tmp_path / "init.nc"),
                   "--out", str(tmp_path / "out")])
    assert getattr(d, runner)(args) == 0
    assert seen == [(door, "gfs_v17", "x1.40962")]


def test_hrrrv5_still_takes_the_plan_route(monkeypatch, tmp_path):
    args = _parse(["adjoint-test", "--mesh", "x1.40962", "--out", str(tmp_path)])
    assert not g.wants(args)
    args = _parse(["adjoint-test", "--suite", "gfs_v17", "--ad-backend", "livetape", "--out", str(tmp_path)])
    assert not g.wants(args)   # the livetape kernel check keeps its own door


@pytest.mark.parametrize("words,named", [(["--plan", "P"], "--plan"), (["--cumulus", "cu_ntiedtke"], "--cumulus"),
                                         (["--inner-model", "simple"], "--inner-model"),
                                         (["--cards", "0,1"], "one card"),
                                         (["--metric", "qr"], "offers ps, qv, theta, theta_m")])
def test_plan_route_words_are_refused_by_name_before_any_card(words, named, tmp_path):
    args = _parse(["adjoint-test", "--suite", "gfs_v17", "--mesh", "x1.40962", "--out", str(tmp_path)] + words)
    with pytest.raises(g.GfsV17DoorError, match=named):
        g.refuse_words(args, "adjoint-test")


def test_gfs_v17_without_init_is_refused_naming_the_start(tmp_path):
    args = _parse(["sensitivity", "--suite", "gfs_v17", "--mesh", "x1.40962", "--out", str(tmp_path)])
    with pytest.raises(g.GfsV17DoorError, match="--init INIT is needed"):
        g.resolve_case(args, "sensitivity")


# ------------------------------------------------------------------ the paired engine's real coverage, no stand-in
def _engine_pins():
    """The installed engine's gfs_v17 pins module, or a skip when the engine has no gfs_v17 derivative package (or
    cannot read its coverage here)."""
    pins = pytest.importorskip("woof.ad.gfs_v17.pins", reason="the installed engine has no woof.ad.gfs_v17")
    if rows.gfs_v17_coverage() is None:
        pytest.skip("the installed engine cannot read its gfs_v17 coverage here (no CuPy)")
    return pins


def test_the_paired_engine_covers_every_gfs_v17_piece_and_the_door_runs():
    """THE BREAKAGE THIS PREVENTS: a hex change to a forward file the engine's gfs_v17 twins pin (the dynamics twin
    pins hex's dycore, coupling and lagged-heating sources by their bytes) stales the twin, and every derivative door
    of the released pair refuses gfs_v17; this test fails on that hex change, naming the stale pieces, instead of the
    first gradient run of a user."""
    _engine_pins()
    cov = rows.gfs_v17_coverage()
    assert cov["missing"] == [] and cov["stale"] == {}, (
        f"the installed engine's gfs_v17 twins no longer cover the step with this hex: missing {cov['missing']}, "
        f"stale pins {cov['stale']}")
    assert rows.no_derivative_reason("gfs_v17") is None
    g.refuse_uncovered("adjoint-test")   # the door goes on


def _unpin(monkeypatch, pins, slot, how):
    """Break one twin's pin in the installed engine's own pin table: ``hash`` gives one pinned item a wrong digest,
    ``drop`` removes the slot's pins (an unpinned twin)."""
    real = pins.load()
    assert slot in real, f"{slot} is not pinned by the installed engine: {sorted(real)}"
    broken = {s: dict(items) for s, items in real.items()}
    if how == "hash":
        item = sorted(broken[slot])[0]
        broken[slot][item] = "0" * 64
    else:
        del broken[slot]
    monkeypatch.setattr(pins, "load", lambda: broken)


def _listed(reason):
    return reason.split("no derivative yet for: ", 1)[1].split(" (NSST is ", 1)[0]


@pytest.mark.parametrize("how", ["hash", "drop"])
def test_a_deliberately_unpinned_twin_is_refused_by_name_and_only_it(how, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: the doors ran gfs_v17 with a twin whose forward had moved (or that no pin ties to
    its forward) and printed a gradient of another model; or refused the whole suite without naming the piece."""
    pins = _engine_pins()
    full = rows.gfs_v17_coverage()
    assert full["missing"] == []
    _unpin(monkeypatch, pins, "sfc_diff", how)
    cov = rows.gfs_v17_coverage()
    assert cov["missing"] == ["sfc_diff"], cov["missing"]
    reason = rows.no_derivative_reason("gfs_v17")
    total = len(full["have"])
    assert f"cover {total - 1} of {total} pieces" in reason, reason
    assert _listed(reason) == "sfc_diff (forward pin stale)", reason
    _public(reason)
    with pytest.raises(rows.AdRowError, match=r"no derivative: .*sfc_diff \(forward pin stale\)"):
        rows.make_row(d.load_table(), "gfs_v17", MESH)


@pytest.mark.parametrize("door,runner", [("tangent", "run_tangent"), ("adjoint-test", "run_adjoint_test"),
                                         ("sensitivity", "run_sensitivity"), ("param-grad", "run_param_grad")])
def test_every_door_refuses_a_deliberately_unpinned_twin_before_any_card(door, runner, monkeypatch, tmp_path):
    """The four front doors, through the installed engine's own coverage: the stale piece is named, nothing is built
    (no window, no plan route), and the plan route is never taken for gfs_v17."""
    pins = _engine_pins()
    _unpin(monkeypatch, pins, "mp_tempo", "hash")
    monkeypatch.setattr(g, "strict_process", lambda name: None)   # the restart into strict numerics is its own test
    monkeypatch.setattr(g, "Run", lambda *a, **k: pytest.fail("the gfs_v17 window was built with a stale twin"))
    monkeypatch.setattr(d, "Context", lambda *a, **k: pytest.fail("the plan route's Context ran for gfs_v17"))
    args = _parse([door, "--suite", "gfs_v17", "--mesh", "x1.40962", "--init", str(tmp_path / "init.nc"),
                   "--out", str(tmp_path / "out")])
    with pytest.raises(d.AdDoorError, match=rf"{door} --suite gfs_v17: no derivative: .*mp_tempo \(forward pin "
                                            r"stale\).*Nothing ran on a card") as e:
        getattr(d, runner)(args)
    assert _listed(str(e.value)) == "mp_tempo (forward pin stale)", str(e.value)


def test_a_twin_the_engine_does_not_register_is_named_as_missing(monkeypatch):
    """A piece with no twin at all (its module gone from the engine's list) reads 'no derivative twin', not stale."""
    _engine_pins()
    step = pytest.importorskip("woof.ad.gfs_v17.step")
    real = step.registered_twins
    monkeypatch.setattr(step, "registered_twins",
                        lambda check_pins=True: {s: c for s, c in real(check_pins).items() if s != "sfc_diff"})
    assert _listed(rows.no_derivative_reason("gfs_v17")) == "sfc_diff (no derivative twin)"
