# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 step's derivative: refused by name where no twin exists, pinned to its forward, gated on real columns.

THE BREAKAGE THIS PREVENTS: (1) a whole-step adjoint run with a slot that has no derivative (skipped or taken as
identity) passes its own dot test and gives a wrong gradient: every slot with no twin must stop the step, by name,
naming each scheme and what is missing; (2) a twin whose forward was edited after it was proven differentiates another function:
its source pin must turn red and the step must refuse its slot; (3) the doors must say exactly how far the twins go.
"""
from __future__ import annotations

import os
import re
from types import SimpleNamespace

import pytest

from woof.ad.gfs_v17 import pins as P
from woof.ad.gfs_v17 import step as S
from woof.core import gfs_group as G
from woof.core import gfs_v17_bind as B


def test_every_slot_of_the_step_has_a_component():
    slots = {s for s, _ in S.step_schedule(microphysics=True)} | set(S.OUTSIDE_GROUP)
    assert slots <= set(S.SLOT_COMPONENTS), sorted(slots - set(S.SLOT_COMPONENTS))


def test_the_step_refuses_every_slot_with_no_twin_by_name():
    cov = S.coverage(microphysics=False, outside=False)
    if not cov["missing"]:
        pytest.skip("every slot has a twin")
    with pytest.raises(S.GfsV17TwinMissing) as e:
        S.GfsV17StepTwin({})
    msg = str(e.value)
    assert "never skipped, never identity" in msg
    assert "ad:" not in msg, f"internal lane name leaked into refusal: {msg}"
    for slot in cov["missing"]:
        assert f"{slot} (no derivative twin)" in msg or f"{slot} (forward pin stale)" in msg


#: A step with some twins missing, one on a stale pin (the shape :func:`S.coverage` returns).
PARTIAL = {"have": ["get_prs_fv3"], "missing": ["sfc_nst", "mp_tempo"], "stale": {"mp_tempo": ["file:core/gfs_v17_host.py"]},
           "missing_reason": {"sfc_nst": S.NO_TWIN, "mp_tempo": S.STALE}}
#: Shapes of build or development labels that must never reach a printed refusal.
NOT_PUBLIC = re.compile(r"\b[a-z]+:[a-z][a-z-]*\b|\b[a-z0-9]+(?:-[a-z0-9]+){2,}\b|\blanes?\b|file:", re.I)


def test_the_refusal_text_names_slots_and_reasons_only():
    assert S.refusal_text(PARTIAL) == "sfc_nst (no derivative twin), mp_tempo (forward pin stale)"
    assert not NOT_PUBLIC.search(S.refusal_text(PARTIAL))


def test_the_step_refusal_a_user_reads_is_slots_and_reasons(monkeypatch):
    monkeypatch.setattr(S, "coverage", lambda **kw: {k: (list(v) if isinstance(v, list) else dict(v))
                                                     for k, v in PARTIAL.items()})
    with pytest.raises(S.GfsV17TwinMissing) as e:
        S.GfsV17StepTwin({})
    msg = str(e.value)
    assert msg.endswith("never skipped, never identity): sfc_nst (no derivative twin), mp_tempo (forward pin stale)"), msg
    assert not NOT_PUBLIC.findall(msg), msg


def test_the_adjoint_door_prints_slots_and_reasons_only(monkeypatch, capsys):
    from woof.ad import cli
    monkeypatch.setattr(S, "coverage", lambda **kw: PARTIAL)
    assert cli._gfs_v17_door(SimpleNamespace(suite="gfs_v17", columns=None), "adjoint") == 2
    out = capsys.readouterr().out
    assert "twins for 1 of 3 pieces: get_prs_fv3" in out, out
    want = "refused by name (never skipped, never identity): sfc_nst (no derivative twin), mp_tempo (forward pin stale)"
    assert want in out, out
    assert not [h for h in NOT_PUBLIC.findall(out) if h not in ("--suite", "--columns")], out


def test_registered_twins_are_pinned_to_their_forward():
    twins = S.registered_twins(check_pins=False)
    assert twins, "no twin registered"
    stale = {s: P.stale(t) for s, t in twins.items() if P.stale(t)}
    assert not stale, f"forward changed under these twins (re-prove, then re-pin): {stale}"


def test_a_pinned_slot_whose_twin_did_not_load_is_named_by_the_pin_check():
    """A pin check that prints no stale line must not pass over a pinned slot whose twin module did not load in the
    process (the boundary-layer and dynamics twins load only with the hex package): it is named as not checked."""
    twins = S.registered_twins(check_pins=False)
    assert P.not_checked(twins) == sorted(set(P.load()) - set(twins))
    one = sorted(twins)[0]
    assert one in P.load()
    assert P.not_checked({s: t for s, t in twins.items() if s != one}).count(one) == 1


def test_the_pin_check_exits_non_zero_on_a_stale_or_unchecked_pin(monkeypatch):
    """``pins --check`` is read by its exit status: a stale pin or a pinned slot whose twin did not load must fail it,
    and only a check with every pin ok passes."""
    twins = S.registered_twins(check_pins=False)
    loaded = {s: t for s, t in twins.items() if not P.stale(t)}
    monkeypatch.setattr(P, "load", (lambda real: lambda: {s: v for s, v in real().items() if s in loaded})(P.load))
    lines = []
    assert P.check(loaded, out=lines.append) == 0, lines
    assert lines and all(line.endswith(" ok") for line in lines), lines
    one = sorted(loaded)[0]
    lines = []
    assert P.check({s: t for s, t in loaded.items() if s != one}, out=lines.append) == 1
    assert any(line.startswith(f"{one} NOT CHECKED") for line in lines), lines
    item = loaded[one].forward[0]
    real = P.digest
    monkeypatch.setattr(P, "digest", lambda it: "0" * 64 if it == item else real(it))
    lines = []
    assert P.check(loaded, out=lines.append) == 1
    assert f"{one} STALE {item}" in lines, lines


def test_a_stale_pin_drops_the_twin_and_the_step_names_it(monkeypatch):
    real = P.digest
    monkeypatch.setattr(P, "digest", lambda item: "0" * 64 if item == "GfsV17Bindings.get_prs_fv3" else real(item))
    assert "get_prs_fv3" not in S.registered_twins(check_pins=True)
    cov = S.coverage(microphysics=False, outside=False)
    assert "get_prs_fv3" in cov["missing"] and "get_prs_fv3" in cov["stale"]
    assert "get_prs_fv3 (forward pin stale)" in S.refusal_text(cov)


def test_a_fused_slot_is_covered_only_through_its_head(monkeypatch):
    twins = S.registered_twins(check_pins=False)
    for slot, head in B.FUSED.items():
        assert S._covered(slot, twins) == (head in twins or slot in twins)


def test_interstitial_twins_follow_the_forward_order():
    order = [s for s, _ in G.physics_schedule()]
    for slot in S.registered_twins(check_pins=False):
        assert slot in order or slot in G.MICROPHYSICS or slot in S.OUTSIDE_GROUP


def test_adjoint_test_door_refuses_gfs_v17_naming_what_is_missing(capsys):
    from argparse import Namespace
    from woof.ad.cli import _gfs_v17_door
    cov = S.coverage()
    rc = _gfs_v17_door(Namespace(suite="gfs_v17", columns=None, json=None), "adjoint-test")
    out = capsys.readouterr().out
    assert rc == 2
    assert f"twins for {len(cov['have'])} of" in out
    if cov["missing"]:
        assert "refused by name" in out and cov["missing"][0] in out


def test_doors_take_only_gfs_v17(capsys):
    from argparse import Namespace
    from woof.ad.cli import _gfs_v17_door
    assert _gfs_v17_door(Namespace(suite="tempo_edmf", columns=None, json=None), "sensitivity") == 2
    assert "only gfs_v17" in capsys.readouterr().out


def _hex_twins_installed() -> bool:
    """The boundary-layer slot's twin is hex's (step.OPTIONAL_MODULES): without hex the step refuses it by name."""
    try:
        import importlib.util
        return importlib.util.find_spec("hexcore.ad.gfs_v17_twins") is not None
    except ImportError:
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not _hex_twins_installed(),
                    reason="install woof hex: the SA-TKE-EDMF slot's twin is hex's, and without it the step refuses that slot")
@pytest.mark.skipif(not os.environ.get("WOOF_GFS_V17_POOL"),
                    reason="set WOOF_GFS_V17_POOL to a reference-harness 00_pool_before_get_prs_fv3.nc (a card)")
def test_twins_pass_their_gates_on_real_columns():
    from woof.ad.gfs_v17.columns import run_columns, verdict
    rep = run_columns(os.environ["WOOF_GFS_V17_POOL"], log=None)
    assert rep["columns"] >= 2000
    assert not verdict(rep), verdict(rep)
    for r in rep["slots"]:
        if "rel" in r.get("dot", {}):
            assert r["dot"]["rel"] <= 1e-12


@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get("WOOF_GFS_V17_POOL"),
                    reason="set WOOF_GFS_V17_POOL to a reference-harness 00_pool_before_get_prs_fv3.nc (a card)")
def test_handover_twins_pass_on_real_columns():
    from woof.ad.gfs_v17 import handover
    from woof.ad.gfs_v17.columns import load_pool
    rep = handover.gates(load_pool(os.environ["WOOF_GFS_V17_POOL"]))
    assert rep["worst_dev"] <= 1e-6, rep
    assert rep["dot_state_in"] <= 1e-12 and rep["dot_state_out"] <= 1e-12, rep
