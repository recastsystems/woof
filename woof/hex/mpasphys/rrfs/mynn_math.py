# SPDX-License-Identifier: Apache-2.0
"""MYNN-EDMF v6.1.1 arithmetic on the RRFS hrrrv5 route: opt-in, OFF by default.

==================  ===================================  =====================================
value               door (``--physics KEY=VALUE``)       word
==================  ===================================  =====================================
exact (default)     ``config_mynn_math=exact``           unset, or ``WOOF_HEX_MYNN_FAST_MATH=0``
fast                ``config_mynn_math=fast``            ``WOOF_HEX_MYNN_FAST_MATH=1``
==================  ===================================  =====================================
"""
from __future__ import annotations

import os
from typing import Any, Mapping

KEY = "config_mynn_math"
KEYS = (KEY,)
WORD = "WOOF_HEX_MYNN_FAST_MATH"
VALUES = ("exact", "fast")

SELECTED = "exact"
_EXPLICIT_EXACT = False


class MynnMathRefusal(ValueError):
    """A MYNN arithmetic selection the run cannot honour, refused by name before any step."""


def selection(explicit: Mapping[str, Any] | None = None, environ: Mapping[str, str] | None = None) -> str:
    """``exact`` or ``fast`` from ``--physics config_mynn_math=...`` and the env word; explicit option wins."""
    environ = os.environ if environ is None else environ
    explicit = {k.strip().casefold(): v for k, v in dict(explicit or {}).items()}
    if KEY in explicit:
        value = str(explicit[KEY]).strip().strip('"\'').casefold()
        if value not in VALUES:
            raise MynnMathRefusal(f"{KEY}={explicit[KEY]!r}: not one of {list(VALUES)}")
        return value
    return "fast" if environ.get(WORD, "0").strip() == "1" else "exact"


def configure(config, explicit: Mapping[str, Any] | None = None):
    """Install the run's selection (module attribute ``SELECTED``); refuse ``fast`` named under strict numerics."""
    global SELECTED, _EXPLICIT_EXACT
    from woof.hex import numerics as _numerics
    explicit_keys = {k.strip().casefold() for k in (explicit or {})}
    value = selection(explicit)
    _EXPLICIT_EXACT = (KEY in explicit_keys and value == "exact")
    if value == "fast" and _numerics.mode() != "fast":
        if KEY in explicit_keys:
            raise MynnMathRefusal(
                f"{KEY}=fast is a fast-numerics option; strict numerics runs the exact MYNN column it proves"
            )
        value = "exact"
    SELECTED = value
    return config


def fast_selected() -> bool:
    from woof.hex import numerics as _numerics
    if _numerics.mode() != "fast":
        return False
    if SELECTED == "fast":
        return True
    if _EXPLICIT_EXACT:
        return False
    if os.environ.get(WORD, "0").strip() == "1":
        return True
    from woof.hex.turbo_controls import fwd_speed_enabled as _fwd_speed_mynn
    return _fwd_speed_mynn()
