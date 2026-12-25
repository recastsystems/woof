"""``--noaa-settings``: a ``hrrrv5`` run with NOAA's own choices wherever this release makes another.

THE BREAKAGE THIS PREVENTS (0.7.13): a plain ``hrrrv5`` run differs from NOAA's RRFS v2 in the microphysics version, the
snow, the soil water, the snow depth and the edge drop counts, each behind a setting of its own on another page, so nobody
who meant to run NOAA's configuration could tell that one of them was missing. docs/hrrrv5-and-noaa.md has the table.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Sequence

SUITE = "hrrrv5"
OPTION = "--noaa-settings"

#: Read by the forecast.
FORECAST_ENVIRONMENT = {"WOOF_HEX_RUC_SNOW": "ruclsm", "WOOF_HEX_RUC_TRANSPIRATION": "ruclsm",
                        "WOOF_HEX_RUC_WATER": "ruclsm", "WOOF_HEX_RUC_GROUND_COVER": "0",
                        "WOOF_HEX_RUC_GROUND_STEP": "ruclsm"}
FORECAST_WORDS = {"--physics-suite": SUITE, "--physics-mode": "exact"}
#: Read by the start and the boundaries, which the composing commands make themselves.
START_ENVIRONMENT = {"WOOF_HEX_RUC_SOIL_STEP": "1d6e370e", "WOOF_HEX_SNOW_DEPTH": "mpas",
                     "WOOF_HEX_SOURCE_CLOUD": "off", "WOOF_HEX_START_NUMBERS": "zero",
                     "WOOF_HEX_START_REPAIRS": "none", "WOOF_HEX_SEA_ICE_SHARE": "off",
                     "WOOF_HEX_RIDGE_TEMPERATURE": "fixed"}
START_WORDS = {"--boundary-recipe": "noaa"}
#: The commands with the option, and whether each makes the start as well.
COMMANDS = {"regional": True, "country": True, "forecast": False}


class NoaaSettingsRefusal(ValueError):
    """The option beside a suite that is not NOAA's."""


def add_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(OPTION, action="store_true",
                        help="hrrrv5 with NOAA's own choices where this release makes others: TEMPO v3.0.3 and no "
                             "corrections, RUC's own melting of snow, transpiration, water, ground cover and ground step, NOAA's soil start and edge drop counts "
                             "(docs/hrrrv5-and-noaa.md)")


def _named(words: Sequence[str], option: str) -> str | None:
    """The value ``option`` has on this line, also inside ``--forecast-arg``."""
    value = None
    for word, following in zip(words, [*words[1:], ""]):
        word = word.removeprefix("--forecast-arg=")
        if word == option:
            value = following.removeprefix("--forecast-arg=")
        elif word.startswith(option + "="):
            value = word.partition("=")[2]
    return value


def apply(command: str | None, argv: Sequence[str], environ: Any = None) -> list[str]:
    """``argv`` with NOAA's words behind it and NOAA's settings in the environment; as it was without the option.

    A word or a setting that the caller names is kept, so one part can still be compared alone."""

    words = [str(word) for word in argv]
    if command not in COMMANDS or OPTION not in words:
        return list(argv)
    env = os.environ if environ is None else environ
    suite = _named(words, "--physics-suite")
    if suite not in (None, SUITE):
        raise NoaaSettingsRefusal(f"{OPTION} is NOAA's RRFS v2, the suite {SUITE}; this run names {suite}")
    start = COMMANDS[command]
    for name, value in {**FORECAST_ENVIRONMENT, **(START_ENVIRONMENT if start else {})}.items():
        env.setdefault(name, value)
    added = [f"{option}={value}" for option, value in {**FORECAST_WORDS, **(START_WORDS if start else {})}.items()
             if _named(words, option) is None]
    print(f"woof hex: {OPTION}: " + " ".join(added) + "; " + ", ".join(
        f"{name}={env[name]}" for name in (*FORECAST_ENVIRONMENT, *(START_ENVIRONMENT if start else ()))),
        file=sys.stderr, flush=True)
    return [*words, *added]
