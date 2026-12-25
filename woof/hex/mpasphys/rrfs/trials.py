# SPDX-License-Identifier: Apache-2.0
"""Named experiments with the storm and boundary-layer schemes of the RRFS suites: opt-in, off by default, experimental.

Each changes a choice of the scheme that calculations or published cases speak against, and none has been compared with
radar and stations on enough days to be a default.  A run that asks for none compiles the text it always did.

=======================================  =====  ================================================================
``--physics KEY=experimental``           id     scheme
=======================================  =====  ================================================================
``config_tempo_drops``                   TX1    TEMPO v3.2.5: number of drops under the melting level
``config_tempo_growth``                  TX2    TEMPO v3.2.5: melting, rain evaporation, riming and collection
``config_mynn_sea_plumes``               MX1    MYNN-EDMF v6.1.1: plumes over the sea
=======================================  =====  ================================================================

The ids stand beside the corrections in the run's receipt."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

VALUES = ("default", "experimental")
#: key -> (id, slot, the module that has a text for it, its name for a message)
TRIALS = {
    "config_tempo_drops": ("TX1", "microphysics", "rrfs.tempo_v325", "TEMPO v3.2.5"),
    "config_tempo_growth": ("TX2", "microphysics", "rrfs.tempo_v325", "TEMPO v3.2.5"),
    "config_mynn_sea_plumes": ("MX1", "pbl", "rrfs.bl_mynnedmf_v611", "MYNN-EDMF v6.1.1"),
}
KEYS = tuple(TRIALS)


class TrialRefusal(ValueError):
    """An experiment the run cannot do, refused by name before any step."""


def _module(config, slot: str) -> str | None:
    """The module that runs ``slot`` in this run, if it is one of the version modules of the RRFS suites."""
    if config is None or not hasattr(config, "table_key"):
        return None
    from . import driver_rrfs as driver
    if not config.active(slot):
        return None
    return driver._running_modules(driver.specification(config), config.selectors, config.backends, config.options,
                                   getattr(config, "mynn_version", "pinned")).get(slot)


def configure(config, explicit: Mapping[str, Any] | None = None):
    """``config`` with the ids of the experiments in ``explicit``; the same object when there is none."""
    ids = set()
    for key, value in dict(explicit or {}).items():
        key, word = key.strip().casefold(), str(value).strip().strip("\"'").casefold()
        if word not in VALUES:
            raise TrialRefusal(f"{key}={value!r}: not one of {list(VALUES)}")
        if word == "default":
            continue
        finding, slot, module, name = TRIALS[key]
        if getattr(config, "mode", None) == "exact":
            raise TrialRefusal(f"{key}=experimental changes {name}; --physics-mode exact runs the schemes word for word")
        if _module(config, slot) != module:
            raise TrialRefusal(f"{key}=experimental changes {name}, which this run does not use; "
                               "the suite hrrrv5 runs it on the card")
        ids.add(finding)
    return replace(config, corrections=frozenset(config.corrections) | ids) if ids else config
