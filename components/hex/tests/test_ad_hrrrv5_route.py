# SPDX-License-Identifier: Apache-2.0
"""With --hrrrv5-rules experimental, a recording from --init runs the forms the switch's rules are of; correct mode
stays refused, and says why the RP1 rules cannot be reached from an hrrrv5 row.

THE BREAKAGE THIS PREVENTS: with the switch on, the derivative route recorded the plain pair add and the twelve-month
ozone, so no rule kind was launched, and the forecast route (the only one that launched them) could not seal at 3 km
("stage-2 residual {upload_needs_live_rule 1092, allocation_first_use_not_whole_write 710}", 2026-11-26): the rules had
never run in a whole window. And the switch's help named MYNN's correct-mode conversions while the doors refuse correct
mode, with no word that hrrrv5 never launches those kernels.
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad.record import route
from woof.hex.mpasphys import radshared_v842 as rs

from pathlib import Path

TREE_SRC = Path(__file__).resolve().parents[1] / "src"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser


def test_the_hrrrv5_rules_route_is_the_derivative_forms_with_the_forecasts_pair_add_and_ozone():
    der, hr = route.words("derivative"), route.words(d.HRRRV5_RECORD_ROUTE)
    assert hr["WOOF_HEX_PAIR_ADD"] == "fused" and hr["WOOF_HEX_OZONE_MONTHS"] == "pair-always"
    # the hail diagnostics (on by default where the mesh is finer than 4 km) have window rules only under the hrrrv5
    # rules: the derivative route leaves them out (a 3 km recording could not seal with them), this route keeps them
    assert der["WOOF_HEX_HAILCAST"] == "0" and "WOOF_HEX_HAILCAST" not in hr
    differ = ("WOOF_HEX_PAIR_ADD", "WOOF_HEX_OZONE_MONTHS", "WOOF_HEX_HAILCAST")
    assert {k: v for k, v in hr.items() if k not in differ} == {k: v for k, v in der.items() if k not in differ}
    assert der["WOOF_HEX_MEMBER_MEMORY"] == hr["WOOF_HEX_MEMBER_MEMORY"] == "single"
    assert route.default() == "derivative"
    assert set(d.RECORD_ROUTES) == set(route.names())


def test_the_switch_picks_the_route_and_an_asked_route_wins():
    off = SimpleNamespace(hrrrv5_rules="shipped", record_route=None)
    on = SimpleNamespace(hrrrv5_rules="experimental", record_route=None)
    assert d.record_route_of(off) == "derivative"
    assert d.record_route_of(on) == "hrrrv5-rules"
    assert d.record_route_of(SimpleNamespace(hrrrv5_rules="experimental", record_route="forecast")) == "forecast"
    assert d.record_route_of(SimpleNamespace()) == "derivative"
    args = _parser().parse_args(["adjoint-test", "--out", "o"])
    assert args.record_route is None and d.record_route_of(args) == "derivative"


def test_the_hrrrv5_rules_route_without_the_switch_is_refused_before_anything_runs():
    with pytest.raises(d.AdDoorError, match="pass --hrrrv5-rules experimental with it"):
        d.refuse_record_route(SimpleNamespace(record_route="hrrrv5-rules", hrrrv5_rules="shipped"), "adjoint-test")
    d.refuse_record_route(SimpleNamespace(record_route="hrrrv5-rules", hrrrv5_rules="experimental"), "adjoint-test")
    d.refuse_record_route(SimpleNamespace(record_route=None, hrrrv5_rules="shipped"), "adjoint-test")
    d.refuse_record_route(SimpleNamespace(record_route="forecast", hrrrv5_rules="shipped"), "tangent")
    _parser().parse_args(["tangent", "--out", "o", "--record-route", "hrrrv5-rules"])


def test_pair_always_launches_the_two_month_form_under_every_memory_policy_and_the_default_is_unchanged():
    assert rs.ozone_month_pair_form({}) and not rs.ozone_month_pair_always({})
    assert rs.ozone_month_pair_form({"WOOF_HEX_OZONE_MONTHS": "pair"})
    assert not rs.ozone_month_pair_always({"WOOF_HEX_OZONE_MONTHS": "pair"})
    assert not rs.ozone_month_pair_form({"WOOF_HEX_OZONE_MONTHS": "all"})
    assert rs.ozone_month_pair_form({"WOOF_HEX_OZONE_MONTHS": "pair-always"})
    assert rs.ozone_month_pair_always({"WOOF_HEX_OZONE_MONTHS": "pair-always"})
    with pytest.raises(ValueError, match="pair, all or pair-always"):
        rs.ozone_month_pair_form({"WOOF_HEX_OZONE_MONTHS": "two"})


def test_correct_mode_stays_refused_with_the_switch_and_names_why_rp1_is_not_reached():
    table = d.load_table()
    plain = SimpleNamespace(physics_mode="correct", hrrrv5_rules="shipped")
    with pytest.raises(d.AdDoorError) as off:
        d.refuse_physics_mode(plain, "adjoint-test", table)
    assert "RP1" not in str(off.value)   # the default refusal, word for word as before
    assert str(off.value) == "adjoint-test: --physics-mode correct: " + table["physics_mode"]["refused"]["correct"]
    with pytest.raises(d.AdDoorError) as on:
        d.refuse_physics_mode(SimpleNamespace(physics_mode="correct", hrrrv5_rules="experimental"),
                              "adjoint-test", table)
    said = str(on.value)
    assert "mynn_pre_rp1" in said and "bl_mynn" in said and "MYNN-EDMF" in said
    assert d.refuse_physics_mode(SimpleNamespace(physics_mode=None, hrrrv5_rules="experimental"),
                                 "adjoint-test", table) == "exact"


def test_rp1_is_the_mpas_suite_mynns_finding_and_every_door_row_is_hrrrv5():
    from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842
    from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS
    assert CORRECTIONS_V842["RP1"]["slots"]["pbl"] == ("bl_mynn",)
    # The fork's suites that name MPAS-A's own MYNN share the row; hrrrv5's MYNN-EDMF never takes it.
    assert tuple(FORK_CORRECTIONS["RP1"]["schemes"]) == ("bl_mynn",)
    assert all(("bl_mynnedmf",) == tuple(FORK_CORRECTIONS[f]["schemes"]) for f in ("MY1", "MY2", "MY3", "MY4", "MY5"))
    rows = d.load_table()["rows"]
    assert rows and {r["suite"] for r in rows.values()} == {"hrrrv5"}
    assert all(name.startswith("hrrrv5") for name in d.load_table()["suites"])


def test_the_recording_routes_upload_the_scrub_tables_where_the_sealer_has_a_rule(monkeypatch):
    from woof.hex.ad.record import env
    monkeypatch.syspath_prepend(str(env.TOOLS))
    import seal_phys_stage2 as seal
    from _layout import PACKAGE_DIR   # (WOOF) the package is woof/hex at the tree's root, not src/hexcore here
    src = PACKAGE_DIR
    alias, verified = seal.shipped_sites(src)
    assert "cuda_solve_region_v841.py:443" in verified
    lines = (src / "cuda_solve_region_v841.py").read_text().splitlines()
    at = [n for n, line in enumerate(lines, 1) if line.strip() == "found = cp.asarray(host)"]
    assert len(at) == 1 and alias[f"cuda_solve_region_v841.py:{at[0]}"] == "cuda_solve_region_v841.py:443"
    for name in ("derivative", "hrrrv5-rules"):
        assert route.words(name)["WOOF_HEX_HALO_TABLE_CACHE"] == "0"
