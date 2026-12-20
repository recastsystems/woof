# SPDX-License-Identifier: Apache-2.0
"""Multipliers on the tendencies the column physics hands the dynamics (EXPERIMENTAL, off by default).

``WOOF_HEX_TENDENCY_MULTIPLIERS="theta=1.02,qv=0.98"`` scales, every step, the phase-one rates a suite row's
physics returns (``woof.hex.cuda_suite_physics_v841.PersistentSuiteCudaPhysicsBackendV841.begin_step``): the
potential-temperature, wind and species tendencies of radiation, the surface, the boundary layer, drag and
convection, before the dynamics couples them.  The names are those of the ``gfs_v17`` derivative door's parameters
(``woof.hex.ad.gfs_v17_door.PARAMS``), whose ``param-grad`` reports dJ/d(alpha) for exactly these multipliers at
alpha = 1, so a forecast can be run at the values a gradient step proposes (``woof hex hillclimb``).

Unset or empty, nothing is read past the environment lookup and every array is the one the physics returned: a
plain forecast is byte for byte the run without this module.  A multiplier of exactly 1 is dropped when the word is
read, so ``theta=1`` runs the default too.  A name outside the list, a value that is not a positive finite number,
or a name the run's physics hands no tendency for, refuses the run before its first step completes, by name.
"""

from __future__ import annotations

import math
import os
from typing import Any, Mapping

ENV = "WOOF_HEX_TENDENCY_MULTIPLIERS"
#: The multipliers, in the derivative door's order (tests/test_tendency_multipliers.py holds them equal to
#: woof.hex.ad.gfs_v17_door.PARAMS).
FIELDS = ("theta", "u", "v", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")
#: A multiplier's name in the forecast's species row when the derivative door spells it differently
#: (woof.hex.ad.gfs_v17_coupled.FIELD_OF_SCALAR: the forecast's TKE tracer is tke_edmf).
SPECIES_NAMES = {"sgs_tke": ("tke_edmf", "sgs_tke", "tke")}

_CACHE: dict[str, Any] = {}


class TendencyMultiplierError(ValueError):
    """The word names a multiplier this run cannot apply; nothing was scaled."""


def parse(text: str | None) -> dict[str, float] | None:
    """``"theta=1.02,qv=0.98"`` -> {"theta": 1.02, "qv": 0.98}; None when nothing differs from 1."""
    if text is None or not text.strip():
        return None
    out: dict[str, float] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, raw = item.partition("=")
        name = name.strip()
        if not sep or name not in FIELDS:
            raise TendencyMultiplierError(
                f"{ENV}: {item!r} is not NAME=VALUE with NAME one of {', '.join(FIELDS)}")
        if name in out:
            raise TendencyMultiplierError(f"{ENV}: {name} is given twice")
        try:
            value = float(raw)
        except ValueError:
            raise TendencyMultiplierError(f"{ENV}: {name}={raw!r} is not a number") from None
        if not math.isfinite(value) or value <= 0.0:
            raise TendencyMultiplierError(f"{ENV}: {name}={raw!r} must be a positive finite number")
        if value != 1.0:
            out[name] = value
    return out or None


def from_environment(environ: Mapping[str, str] | None = None) -> dict[str, float] | None:
    """The process's multipliers, read once (ranks and subprocesses inherit the word)."""
    if environ is not None:
        return parse(environ.get(ENV))
    text = os.environ.get(ENV)
    if _CACHE.get("text") != text or "value" not in _CACHE:
        _CACHE["value"] = parse(text)
        _CACHE["text"] = text
    return _CACHE["value"]


def _scaled(array: Any, value: float) -> Any:
    return array * array.dtype.type(value)


def scale_rates(*, du: Any, dv: Any, dtheta: Any, dscalars: Mapping[str, Any],
                multipliers: Mapping[str, float]) -> tuple[Any, Any, Any, dict[str, Any], dict[str, str]]:
    """New arrays for every multiplied rate (the physics' own arrays are not written); the rest are returned as they
    came.  Works on CuPy and NumPy arrays alike.  Returns (du, dv, dtheta, dscalars, {multiplier: field it scaled})."""
    scalars = dict(dscalars)
    applied: dict[str, str] = {}
    for name, value in multipliers.items():
        if name == "theta":
            dtheta, applied[name] = _scaled(dtheta, value), "dtheta"
        elif name == "u":
            du, applied[name] = _scaled(du, value), "du"
        elif name == "v":
            dv, applied[name] = _scaled(dv, value), "dv"
        else:
            key = next((k for k in SPECIES_NAMES.get(name, (name,)) if k in scalars), None)
            if key is None:
                raise TendencyMultiplierError(
                    f"{ENV}: {name}: this run's physics hands the dynamics no {name} tendency (it hands "
                    f"theta, u, v and {', '.join(sorted(scalars)) or 'no species'}); the multiplier would change "
                    "nothing")
            scalars[key] = _scaled(scalars[key], value)
            applied[name] = key
    return du, dv, dtheta, scalars, applied


def receipt(multipliers: Mapping[str, float] | None, applied: Mapping[str, str] | None = None) -> dict[str, Any]:
    return {"env": ENV, "multipliers": dict(multipliers or {}), "applied_to": dict(applied or {}),
            "what": "phase-one physics tendencies scaled before coupling (experimental, off by default)"}
