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
    slots = {row["selector"]: row["schemes"] for row in matches[0][1]["slots"].values()
             if row.get("selector") in _SLOT_WORDS and "option_values" not in row and "selector_type" not in row}
    for key, scheme in picks:
        if key not in slots or scheme == "suite" or scheme in slots[key]:
            continue
        kind = _SLOT_WORDS[key]
        offered = ", ".join(name for name in slots[key] if name != "off")
        text = (f"{scheme} is not a {kind} scheme of the {suite} suite, which runs MPAS physics "
                f"(it has {offered}).")
        if scheme in (load_table().get("options", {}).get(key) or {}):
            named = arwen_suite()
            text += (f" {scheme} runs with hex's ArWen physics: add --physics-suite={named} "
                     f"(on the regional, country and global doors, --forecast-arg=--physics-suite={named}).")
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
