"""--hrrrv5-rules experimental is refused by name for whole windows in this release, before any card.

THE BREAKAGE THIS PREVENTS: the one whole 3 km window run with the switch (2026-11-26) failed the dot test's drift bar
(8 of 8 directions one-signed); a gradient taken with the switch would carry that one-signed term unseen."""
import argparse
import inspect

import pytest

from woof.hex import ad_doors


def _args(rules):
    return argparse.Namespace(hrrrv5_rules=rules)


def test_the_switch_is_refused_by_name_and_the_default_is_not():
    assert ad_doors.HRRRV5_RULES_REFUSED
    with pytest.raises(ad_doors.AdDoorError, match="--hrrrv5-rules experimental"):
        ad_doors.refuse_hrrrv5_rules(_args("experimental"), "adjoint-test")
    ad_doors.refuse_hrrrv5_rules(_args("shipped"), "adjoint-test")
    ad_doors.refuse_hrrrv5_rules(argparse.Namespace(), "adjoint-test")


@pytest.mark.parametrize("name", ["run_tangent", "run_adjoint_test", "run_sensitivity", "run_param_grad"])
def test_each_door_refuses_before_anything_else(name):
    body = inspect.getsource(getattr(ad_doors, name)).splitlines()
    first = next(line for line in body[1:] if line.strip() and not line.strip().startswith(("#", '"""')))
    assert "refuse_hrrrv5_rules(args," in first


def test_the_help_says_it_is_refused():
    parser = argparse.ArgumentParser(prog="woof hex")
    ad_doors.add_ad_parsers(parser.add_subparsers(dest="command"))
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices["adjoint-test"]
    rules = next(a for a in sub._actions if "--hrrrv5-rules" in a.option_strings)
    assert "REFUSED in this build" in rules.help
