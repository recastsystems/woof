"""A recipe chooses the storm rules by name; a wrong name or value is refused, a rule left out has its standing value."""
import pytest

from woof_rda.config import load_and_validate_config, validate_fourdvar_config
from woof_rda.engines.fourdvar.storm_rules import BEFORE, STANDING, storm_rules
from woof_rda.errors import RefusedInputError


@pytest.mark.parametrize("background", ["rrfs", "hrrr"])
def test_the_shipped_recipes_have_the_standing_rules(background):
    cfg, _, _ = load_and_validate_config("4dvar", background=background)
    assert storm_rules(cfg["observations"]) == STANDING


def test_one_rule_changes_alone():
    for name, value in STANDING.as_dict().items():
        got = storm_rules({"storm_rules": {name: not value}}).as_dict()
        assert got.pop(name) is (not value) and got == {k: v for k, v in STANDING.as_dict().items() if k != name}
    assert storm_rules({"storm_rules": BEFORE.as_dict()}) == BEFORE


@pytest.mark.parametrize("asked", [{"no_such_rule": True}, {"added_rain_has_forecast_drops": "no"}, ["added_rain_has_forecast_drops"]])
def test_a_wrong_rule_is_refused(asked):
    cfg, _, _ = load_and_validate_config("4dvar", background="rrfs")
    cfg["observations"] = {**cfg["observations"], "storm_rules": asked}
    with pytest.raises(RefusedInputError, match="storm_rules"):
        validate_fourdvar_config(cfg)
