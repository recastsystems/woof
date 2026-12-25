"""The rules of 1.2.8 to 1.2.11 for storm water, moisture and radar weights that a recipe can choose, one line each.

A recipe says ``observations: {storm_rules: {name: value}}``; a name it leaves out has the value of STANDING. The values of
BEFORE give the rules of 1.2.7.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping


@dataclass(frozen=True)
class StormRules:
    # an echo asks for moist air only above the height where the lowest air saturates when lifted; false: at every height
    moist_air_above_cloud_base_only: bool = True
    # radar echo's weight is set by the number of reports of 5 dBZ and more, those the cost reads; false: by all of them
    echo_weight_from_reports_read: bool = True
    # rain the forecast does not have may be added only near or above freezing; false: at any temperature
    rain_added_near_freezing_or_warmer_only: bool = True
    # rain the analysis adds is written with the forecast's own drop sizes; false: with the drop number of the inner model
    added_rain_has_forecast_drops: bool = True
    # radial wind is averaged over the depth of the beam and the fall speed of the echo is taken out; false: neither
    radial_wind_over_beam_without_fall: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


STANDING = StormRules()
BEFORE = StormRules(**{f.name: False for f in fields(StormRules)})


def storm_rules(observations: Mapping[str, Any]) -> StormRules:
    """The rules of a recipe's ``observations`` section; ValueError for a name or a value that is none."""
    asked = observations.get("storm_rules") or {}
    names = [f.name for f in fields(StormRules)]
    if not isinstance(asked, Mapping):
        raise ValueError("observations.storm_rules must be a list of names with true or false")
    for name, value in asked.items():
        if name not in names:
            raise ValueError(f"observations.storm_rules.{name} is not known; the names are {', '.join(names)}")
        if not isinstance(value, bool):
            raise ValueError(f"observations.storm_rules.{name} must be true or false, not {value!r}")
    return StormRules(**{**STANDING.as_dict(), **asked})
