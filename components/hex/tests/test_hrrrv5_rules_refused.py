"""--hrrrv5-rules experimental: the double cloud tangent, the verdict door open on every row, gradients per row.

0.7.4: the switch runs on whole windows with one line saying what was measured (the one whole 3 km window with the
float32 tangent, 2026-11-26, leaned on the dot test's drift bar: 8 of 8 directions one-signed, about 7e-9 relative).
The switch now runs the double tangent; adjoint-test (its output is the verdict) runs on every row; a gradient door on
a row with no passing receipt runs with one line naming that, and a row whose entry names a measured FAIL is refused."""
import argparse
import inspect
import json
from pathlib import Path

import pytest

from woof.hex import ad_doors

THREE_KM = "hrrrv5-q3.96.38278.n40.60w91.30"
TWELVE_KM = "hrrrv5-q12.96.2890.n40.60w91.30"
GRADIENT_DOORS = ("tangent", "sensitivity", "param-grad")


def _args(rules):
    return argparse.Namespace(hrrrv5_rules=rules)


def _rows():
    return json.loads((Path(ad_doors.__file__).parent / "data" / "ad-doors.v1.json").read_text())["rows"]


def test_the_switch_runs_with_its_measured_drift_said(capsys):
    assert not ad_doors.HRRRV5_RULES_REFUSED
    ad_doors.refuse_hrrrv5_rules(_args("experimental"), "adjoint-test")
    assert "8 of 8 directions one-signed" in capsys.readouterr().out
    ad_doors.refuse_hrrrv5_rules(_args("shipped"), "adjoint-test")
    assert capsys.readouterr().out == ""
    ad_doors.refuse_hrrrv5_rules(argparse.Namespace(), "adjoint-test")


@pytest.mark.parametrize("row", [THREE_KM, TWELVE_KM])
def test_the_verdict_door_runs_the_switch_on_every_row(row):
    ad_doors.refuse_hrrrv5_rules_row(row, _rows()[row], _args("experimental"), "adjoint-test")


@pytest.mark.parametrize("row", [THREE_KM, TWELVE_KM])
@pytest.mark.parametrize("door", GRADIENT_DOORS)
def test_a_gradient_door_on_an_unchecked_row_runs_with_one_line(row, door, capsys):
    table_row = {k: v for k, v in _rows()[row].items() if k != "hrrrv5_rules"}
    ad_doors.refuse_hrrrv5_rules_row(row, table_row, _args("experimental"), door)   # 0.7.4: a line, not a refusal
    out = capsys.readouterr().out
    assert "no adjoint-test with the hrrrv5 rules" in out
    assert f"adjoint-test --row {row} --hrrrv5-rules experimental" in out
    ad_doors.refuse_hrrrv5_rules_row(row, table_row, _args("shipped"), door)   # the default: nothing said
    opened = {**table_row, "hrrrv5_rules": {"passed": "receipt.json"}}
    ad_doors.refuse_hrrrv5_rules_row(row, opened, _args("experimental"), door)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("door", GRADIENT_DOORS)
def test_a_row_with_a_measured_fail_is_refused_by_name(door):
    failed = {**_rows()[TWELVE_KM], "hrrrv5_rules": {"failed": "fail-receipt.json"}}
    with pytest.raises(ad_doors.AdDoorError, match="fail-receipt.json") as caught:
        ad_doors.refuse_hrrrv5_rules_row(TWELVE_KM, failed, _args("experimental"), door)
    assert "Nothing ran" in str(caught.value)
    ad_doors.refuse_hrrrv5_rules_row(TWELVE_KM, failed, _args("experimental"), "adjoint-test")   # the verdict runs
    ad_doors.refuse_hrrrv5_rules_row(TWELVE_KM, failed, _args("shipped"), door)   # the default: never refused


def test_the_row_check_and_the_tangent_are_in_the_context_before_any_card_or_card_family():
    body = inspect.getsource(ad_doors.Context.__init__)
    assert body.index("refuse_hrrrv5_rules_row(") < body.index("refuse_no_local_gpu()")
    assert body.index("self.row = hrrrv5_rules_row(") < body.index("_rows.arch_row(")


@pytest.mark.parametrize("name", ["run_tangent", "run_adjoint_test", "run_sensitivity", "run_param_grad"])
def test_each_door_checks_the_switch_before_anything_else(name):
    body = inspect.getsource(getattr(ad_doors, name)).splitlines()
    first = next(line for line in body[1:] if line.strip() and not line.strip().startswith(("#", '"""')))
    assert "refuse_hrrrv5_rules(args," in first


@pytest.mark.parametrize("row", [THREE_KM, TWELVE_KM])
def test_the_switch_runs_the_double_tangent_in_place_of_the_float32_one(row):
    table_row = _rows()[row]
    assert table_row["assets"]["tempo_tlf_cubin"] == "latest/img/tlfd-fp32.cubin"
    got = ad_doors.hrrrv5_rules_row(table_row, _args("experimental"), "adjoint-test")
    assert got["assets"]["tempo_tlf_cubin"] == ad_doors.HRRRV5_RULES_TLF == "latest/img/ti2.tlf.cubin"
    assert {k: v for k, v in got["assets"].items() if k != "tempo_tlf_cubin"} == {
        k: v for k, v in table_row["assets"].items() if k != "tempo_tlf_cubin"}
    assert table_row["assets"]["tempo_tlf_cubin"] == "latest/img/tlfd-fp32.cubin"   # the table is not changed


@pytest.mark.parametrize("row", sorted(_rows()))
def test_without_the_switch_every_row_is_untouched(row):
    table_row = _rows()[row]
    assert ad_doors.hrrrv5_rules_row(table_row, _args("shipped"), "adjoint-test") is table_row
    assert ad_doors.hrrrv5_rules_row(table_row, argparse.Namespace(), "tangent") is table_row


def test_the_double_tangent_is_in_the_row_file_every_door_fetches_and_in_the_sm90_pack():
    root = Path(ad_doors.__file__).parent / "data"
    assets = json.loads((root / "ad-assets.json").read_text())["assets"]
    holds = [h for a in assets.values() if a.get("kind") == "ad-row" for h in a.get("holds") or ()]
    assert any(ad_doors.HRRRV5_RULES_TLF.startswith(h) for h in holds)
    packs = json.loads((root / "ad-doors.v1.json").read_text())["arch_packs"]
    assert packs["sm_90"]["paths"][ad_doors.HRRRV5_RULES_TLF] == "sm_90/" + ad_doors.HRRRV5_RULES_TLF


def test_a_row_already_on_the_double_tangent_is_left_as_it_is():
    row = _rows()["hrrrv5-x1.40962"]
    assert row["assets"]["tempo_tlf_cubin"] == ad_doors.HRRRV5_RULES_TLF
    assert ad_doors.hrrrv5_rules_row(row, _args("experimental"), "adjoint-test") is row


def test_the_help_says_where_it_runs():
    parser = argparse.ArgumentParser(prog="woof hex")
    ad_doors.add_ad_parsers(parser.add_subparsers(dest="command"))
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices["adjoint-test"]
    rules = next(a for a in sub._actions if "--hrrrv5-rules" in a.option_strings)
    assert "double-precision cloud tangent" in rules.help and "REFUSED in this build" not in rules.help


@pytest.mark.parametrize("cloud", ["gated", "number"])
def test_a_cloud_route_runs_its_own_double_tangent_with_the_switch(cloud):
    """The 3 km row's cloud-derivative routes put their own float32 tangent in the row's place (route_row); with the
    switch the route's double form of the same rule (also_packed tlfd64) runs instead, and the receipt's route list
    names it with its pin."""
    table_row = _rows()[THREE_KM]
    args = argparse.Namespace(hrrrv5_rules="experimental", cloud_derivative=cloud, boundary_layer=None)
    row, taken = ad_doors.route_row(table_row, args)
    route = table_row["gradient_line"]["cloud_derivative"]["routes"][cloud]
    assert row["assets"]["tempo_tlf_cubin"] == route["assets"]["tempo_tlf_cubin"]["path"]
    got, got_taken = ad_doors.hrrrv5_rules_route_tangent(row, taken, args, "adjoint-test")
    assert got["assets"]["tempo_tlf_cubin"] == route["also_packed"]["path"] and "tlfd64" in route["also_packed"]["path"]
    item = next(i for i in got_taken if i["asset"] == "tempo_tlf_cubin")
    assert item["path"] == route["also_packed"]["path"] and item["sha256"] == route["also_packed"]["sha256"]
    assert {k: v for k, v in got["assets"].items() if k != "tempo_tlf_cubin"} == {
        k: v for k, v in row["assets"].items() if k != "tempo_tlf_cubin"}


@pytest.mark.parametrize("cloud", [None, "gated", "number", "shipped"])
def test_without_the_switch_a_cloud_route_is_untouched(cloud):
    table_row = _rows()[THREE_KM]
    args = argparse.Namespace(hrrrv5_rules="shipped", cloud_derivative=cloud, boundary_layer=None)
    row, taken = ad_doors.route_row(table_row, args)
    got, got_taken = ad_doors.hrrrv5_rules_route_tangent(row, taken, args, "adjoint-test")
    assert got is row and got_taken is taken


def test_the_route_tangent_comes_after_route_row_in_the_context():
    body = inspect.getsource(ad_doors.Context.__init__)
    assert body.index("route_row(self.row, args)") < body.index("hrrrv5_rules_route_tangent(")
