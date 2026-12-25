# SPDX-License-Identifier: Apache-2.0
"""A scheme picked over an MPAS physics suite that the suite's physics does not have is refused by name, at the door.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.8 candidate, 16 Dec 2026): ``woof hex regional
--forecast-arg=--physics=config_microp_scheme=mp_p3`` takes the regional default suite, ``convection_permitting``, which
runs MPAS-A's own physics.  That physics has no P3, and nothing said so until the forecast started: the run downloaded
its analysis, built its mesh, start and boundaries, and then stopped with "illegal MPAS v8.4.2
config_microp_scheme='mp_p3'".  P3 is a scheme of hex's ArWen physics, which another suite runs.

The schemes are read from the suites table, the one the forecast door resolves the run with, so this refuses only what
that door would refuse.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .errors import MpasPortError

#: The scheme slots, in the words the sentence uses.
_SLOT_WORDS = {
    "config_microp_scheme": "microphysics", "config_convection_scheme": "convection", "config_pbl_scheme":
    "boundary-layer", "config_sfclayer_scheme": "surface-layer", "config_lsm_scheme": "land-surface",
    "config_gwdo_scheme": "gravity-wave drag", "config_radt_lw_scheme": "longwave radiation",
    "config_radt_sw_scheme": "shortwave radiation", "config_radt_cld_scheme": "cloud-fraction"}


class SchemeRouteRefusal(MpasPortError, ValueError):
    """A scheme the run's suite cannot run: refused by name, before any download."""


def _slots(row: Any) -> dict[str, Any]:
    return {slot["selector"]: slot["schemes"] for slot in row["slots"].values()
            if slot.get("selector") in _SLOT_WORDS and "option_values" not in slot and "selector_type" not in slot}


def _word(scheme: str) -> str:
    return scheme.strip().strip("'\"").strip()


def carrier(suite: str | None, picks: Iterable[str]) -> dict[str, Any] | None:
    """The suite that runs every ``KEY=SCHEME`` of ``picks`` with ``suite``'s other schemes, or None when ``suite``
    itself has them all or no row of physics-guide.v1.json's ``carriers`` does: ``{"suite", "physics", "words"}``."""
    import json
    from importlib import resources

    from .mpasphys.forecast_v842 import load_table, suite_route_matches
    from .physics_guide import TABLE_PATH

    matches = suite_route_matches(suite) if suite else []
    if len(matches) != 1:
        return None
    have = _slots(matches[0][1])
    asked = {key.strip().casefold(): _word(value) for key, _, value in (pick.partition("=") for pick in picks)}
    asked = {key: value for key, value in asked.items() if key in have and value != "suite"}
    missing = [key for key, value in asked.items() if value not in have[key]]
    if not missing:
        return None
    table = json.loads(resources.files("woof.hex").joinpath(TABLE_PATH).read_text(encoding="utf-8"))["carriers"]
    options = load_table().get("options") or {}
    for row in table.get(suite) or ():
        if any(key not in row.get("only", asked) for key in missing):
            continue
        routed = suite_route_matches(row["suite"])
        schemes = _slots(routed[0][1]) if len(routed) == 1 else {key: options.get(key) or {} for key in have}
        if all(value in schemes.get(key, ()) for key, value in asked.items()):
            goes = {key for key, owner in row.get("with", {}).items() if owner in asked} | set(asked)
            return {"suite": row["suite"], "words": row["words"],
                    "physics": [item for item in row["physics"] if item.partition("=")[0] not in goes]}
    return None


def refusal(forecast_args: Iterable[Any]) -> str | None:
    """The sentence that refuses the run, or None: a ``--forecast-arg`` list (or the forecast door's own flags) that
    names one of MPAS-A's suites and a scheme that suite's physics does not have."""
    from .convective_ice import _pairs
    from .mpasphys.forecast_v842 import load_table, suite_route_matches
    from .physics_default import _unwrap, arwen_suite

    suite = pins = None
    picks: list[tuple[str, str]] = []
    for flag, value in _pairs(_unwrap(forecast_args)):
        if flag == "--physics-suite":
            suite = value
        elif flag == "--physics-pin-set":
            pins = value
        elif flag == "--physics":
            key, equals, scheme = value.partition("=")
            if equals:
                picks.append((key.strip().casefold(), scheme.strip().strip("'\"").strip()))
    matches = suite_route_matches(suite, pins) if suite else []
    if len(matches) != 1:
        return None  # an ArWen-physics suite, or a name the forecast door itself refuses
    slots = _slots(matches[0][1])
    for key, scheme in picks:
        if key not in slots or scheme == "suite" or scheme in slots[key]:
            continue
        kind = _SLOT_WORDS[key]
        offered = ", ".join(name for name in slots[key] if name != "off")
        text = (f"{scheme} is not a {kind} scheme of the {suite} suite, which runs MPAS physics "
                f"(it has {offered}).")
        carried = carrier(suite, [f"{name}={value}" for name, value in picks])
        if carried is not None:
            words = " ".join([f"--physics-suite {carried['suite']}",
                              *(f"--physics {item}" for item in carried["physics"])])
            text += f" {scheme} runs with the same other schemes on {carried['words']}: {words}."
        elif scheme in (load_table().get("options", {}).get(key) or {}):
            text += f" {scheme} runs with hex's ArWen physics: --physics-suite {arwen_suite()}."
        if suite != "hrrrv5" and scheme in _slots(suite_route_matches("hrrrv5")[0][1]).get(key, ()):
            text += " NOAA's RRFS v2 physics has it too: --physics-suite hrrrv5."
        return text
    return None


def door_flags(arguments: Any) -> list[str]:
    """The flags :func:`refusal` reads, from the forecast door's parsed arguments."""
    return [f"--{name.replace('_', '-')}={value}" for name in ("physics_suite", "physics_pin_set")
            if (value := getattr(arguments, name, None)) is not None] + [
        f"--physics={item}" for item in (getattr(arguments, "physics", None) or ())]


def require(forecast_args: Iterable[Any]) -> None:
    message = refusal(forecast_args)
    if message:
        raise SchemeRouteRefusal(message)
