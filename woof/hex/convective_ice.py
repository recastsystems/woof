# SPDX-License-Identifier: Apache-2.0
"""P3 and ISHMAEL with a convection scheme need a woof that gives convective ice its particle number.

THE BREAKAGE THIS PREVENTS (6 May 2024 storms, 3 km, gpuwm 3.0.15): a convection scheme hands P3 (mp 50 to 53) and
ISHMAEL (mp 55) ice mass with no number, and the scheme holds that ice at its largest particle, 48.8 mg; 83 percent of
the ice cells of a 3 km run were there after 30 minutes and the map drew 25 to 30 dBZ of false echo everywhere.
gpuwm 3.0.16 numbers the fed ice (``woof.core.fed_numbers``).  On an older woof such a run is refused by name at the
first door that knows the microphysics and the convection choice, before any download or mesh, and the suite
constructor refuses it again as a backstop.  A run with convection off, any other microphysics, or an engine that
carries the module is admitted as before.

The check reads the door's own words: ``--physics KEY=VALUE`` (``config_microp_scheme`` or ``mp_physics``,
``config_convection_scheme`` or ``cu_physics``), ``--convection``, ``--physics-suite`` and ``--physics-namelist``,
whether given to the forecast door or passed through ``--forecast-arg``.  Convection left to the door (``auto``) is on:
hex turns it on at every spacing of 3 km and coarser, and in the coarse cells of every variable mesh, except for P3 and
ISHMAEL on a limited-area mesh whose finest cell is under 4 km (woof.hex.convection_admission, 2026-12-15).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import re
from typing import Any

#: The engine module that numbers fed ice (gpuwm 3.0.16).
FED_NUMBERS_MODULE = "woof.core.fed_numbers"
#: P3 (one to four ice categories) and ISHMAEL, as WRF numbers them.
P3_FAMILY = frozenset({50, 51, 52, 53, 55})
#: The engine id of this need in data/engine-support.v1.json.
FEATURE = "p3-convective-number"
_SUITES = Path(__file__).resolve().parent / "data" / "profiles" / "mpas-physics-suites.v1.json"
_OFF = {"off", "0", "none", "false"}


from .errors import MpasPortError


class ConvectiveIceRefusal(MpasPortError, ValueError):
    """P3 or ISHMAEL with convection on, on a woof that cannot number the convective ice.  A refusal by name (the
    console prints it in one line and a composing door records the stage as refused, not failed)."""


def engine_numbers_fed_ice() -> bool:
    from importlib.util import find_spec

    try:
        return find_spec(FED_NUMBERS_MODULE) is not None
    except (ImportError, ValueError):
        return False


def _table() -> Mapping[str, Any]:
    return json.loads(_SUITES.read_text(encoding="utf-8"))


def microphysics_number(value: Any) -> int | None:
    """WRF's mp_physics number of a microphysics selector (``mp_p3``) or number, or None."""
    if value is None:
        return None
    text = str(value).strip().strip("'\"")
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    option = (_table().get("options", {}).get("config_microp_scheme", {}) or {}).get(text)
    if isinstance(option, Mapping):
        engine = option.get("engine") or {}
        if "mp_physics" in engine:
            return int(engine["mp_physics"])
    return None


def _pairs(tokens: Iterable[Any]) -> list[tuple[str, str]]:
    """``(flag, value)`` of a forecast door argument list, ``--flag=value`` or ``--flag value``."""
    items = [str(t) for t in tokens or ()]
    out: list[tuple[str, str]] = []
    index = 0
    while index < len(items):
        flag, equals, value = items[index].partition("=")
        if flag.startswith("--") and not equals and index + 1 < len(items) and not items[index + 1].startswith("--"):
            index += 1
            value = items[index]
        if flag.startswith("--"):
            out.append((flag, value))
        index += 1
    return out


def _namelist(path: str) -> dict[str, str]:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}  # the forecast door refuses an unreadable namelist by name
    found = {}
    for key in ("config_microp_scheme", "config_convection_scheme", "config_physics_suite"):
        match = re.search(rf"(?im)^\s*{key}\s*=\s*['\"]?([A-Za-z0-9_.-]+)", text)
        if match:
            found[key] = match.group(1)
    return found


def selection(*, physics: Iterable[str] = (), convection: str | None = None, suite: str | None = None,
              namelist: str | None = None, overrides: Mapping[str, Any] | None = None) -> tuple[int | None, str]:
    """``(mp_physics, convection)`` a request names: overrides over ``--physics`` over the namelist over the suite.
    ``convection`` is ``off``, ``on`` or ``auto`` (the door's own choice)."""
    selectors: dict[str, Any] = selection_selectors(suite) if suite else {}
    if namelist:
        found = _namelist(namelist)
        if "config_physics_suite" in found and not suite:
            selectors.update(selection_selectors(found["config_physics_suite"]))
        selectors.update({k: v for k, v in found.items() if k != "config_physics_suite"})
    for text in physics or ():
        key, _, value = str(text).partition("=")
        selectors[key.strip()] = value.strip()
    selectors.update(dict(overrides or {}))
    mp = None
    for key in ("mp_physics", "config_microp_scheme"):
        if key in selectors:
            mp = microphysics_number(selectors[key])
            break
    cu = convection if convection not in (None, "auto") else None
    if cu is None:
        for key in ("cu_physics", "config_convection_scheme"):
            if key in selectors:
                cu = str(selectors[key])
                break
    if cu is None or str(cu).strip().lower() == "auto":
        state = "auto"
    else:
        state = "off" if str(cu).strip().strip("'\"").lower() in _OFF else "on"
    return mp, state


def selection_selectors(suite: str) -> dict[str, Any]:
    table = _table()
    row = (table.get("mpas_suites", {}).get("suites", {}) or {}).get(suite)
    if row is None:
        row = next((r.get("selectors") or {} for r in table.get("suites", ()) if r.get("name") == suite), {})
    return {k: v for k, v in dict(row or {}).items() if k in ("config_microp_scheme", "config_convection_scheme")}


def forecast_args_selection(forecast_args: Iterable[Any], overrides: Mapping[str, Any] | None = None
                            ) -> tuple[int | None, str]:
    """The selection a ``--forecast-arg`` list hands the forecast door."""
    physics, convection, suite, namelist = [], None, None, None
    for flag, value in _pairs(forecast_args):
        if flag == "--physics":
            physics.append(value)
        elif flag == "--convection":
            convection = value
        elif flag == "--physics-suite":
            suite = value
        elif flag == "--physics-namelist":
            namelist = value
    return selection(physics=physics, convection=convection, suite=suite, namelist=namelist, overrides=overrides)


def refusal(mp_physics: int | None, convection: str, *, nominal_dx_m: float | None = None,
            coarsest_dx_m: float | None = None, installed: str | None = None,
            limited_area: bool = False) -> str | None:
    """The one sentence that refuses the run, or None when it is admitted."""
    if mp_physics not in P3_FAMILY or convection == "off" or engine_numbers_fed_ice():
        return None
    if convection == "auto" and nominal_dx_m is not None:
        from .convection_admission import CONVECTION_OFF_BELOW_M, explicit_ice_without_convection
        coarsest = nominal_dx_m if coarsest_dx_m is None else coarsest_dx_m
        if max(float(nominal_dx_m), float(coarsest)) < CONVECTION_OFF_BELOW_M:
            return None  # the door turns convection off on this mesh
        if explicit_ice_without_convection(min(float(nominal_dx_m), float(coarsest)), microphysics=mp_physics,
                                           limited_area=limited_area):
            return None  # P3 and ISHMAEL on a limited-area mesh under 4 km: the door turns convection off
    from .engine_pin import feature_needs, installed_version

    have = installed if installed is not None else (installed_version() or "of unknown version")
    name = "ISHMAEL" if mp_physics == 55 else "P3"
    return (f"{name} with a convection scheme needs woof {feature_needs(FEATURE)} or later, and this install has "
            f"woof {have}: convection would hand {name} ice without a particle number, and the run would draw "
            "25 to 30 dBZ of false echo over the whole map. Install woof "
            f"{feature_needs(FEATURE)} or later, or run with --convection off.")


def require(mp_physics: int | None, convection: str, **keywords: Any) -> None:
    message = refusal(mp_physics, convection, **keywords)
    if message:
        raise ConvectiveIceRefusal(message)


def require_forecast_args(forecast_args: Iterable[Any], overrides: Mapping[str, Any] | None = None,
                          **keywords: Any) -> None:
    """The outer doors' check (global, regional, country, zoom globe, their ensembles), before any download: first a
    scheme the named suite cannot run (:mod:`woof.hex.scheme_routes`), then the convective ice. ``keywords`` are
    :func:`refusal`'s mesh words, when the door knows them (the regional door: its fine spacing and
    ``limited_area=True``)."""
    from .scheme_routes import require as require_route

    require_route(forecast_args)
    require(*forecast_args_selection(forecast_args, overrides), **keywords)
