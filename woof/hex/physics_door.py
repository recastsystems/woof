"""``woof hex physics``: the named physics suites, on the host, with no card.

Three verbs, all read from the one suite table (woof.hex.physics_suites):

* ``list``    -- every named suite in plain words (woof.hex.physics_guide); with
  ``--json``, the suites with their schemes and every option the column seams
  carry or refuse (with the breakage and the follow-up);
* ``resolve`` -- what a ``--physics-suite``/``--physics`` request runs: the
  seam, the backend row, the convection request, the differences.  A suite
  the forecast door sends down an MPAS suite route (the ``suite_routes`` of
  the mpasphys_v842 and mpasphys_rrfs rows) reports that route, resolved by
  the door's own ``woof.hex.mpasphys.forecast_v842.native_route``;
* ``import``  -- a ``namelist.atmosphere``, option by option, read by the rules
  the forecast door runs it with: on the MPAS suite route when it names one of
  MPAS's suites, else on hex's column suites (woof.hex.physics_namelist).

The forecast door takes the same flags, so a request checked here is the
request the door resolves.  Exit status: 0 resolved, 3 refused.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Mapping

from .errors import ConfigurationRefusal

REFUSED_EXIT = 3


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=False, default=str))


def _mesh_spacing(mesh: str | None) -> float | None:
    """The registered row's declared spacing, so ``auto`` cumulus resolves
    here as the forecast door resolves it; ``None`` for no or an unknown mesh."""

    if mesh is None:
        return None
    from .forecast_door import load_registry

    row = load_registry().get(mesh)
    return None if row is None else getattr(row, "nominal_dx_m", None)


def _route_providers(table: Any) -> list[tuple[str, Any]]:
    """The table rows that carry an MPAS suite route, chosen as forecast_v842.native_route chooses them."""
    return [(key, row) for key, row in table.items()
            if isinstance(row, Mapping) and (row.get("backend") == "mpasphys" or row.get("backend_row") == key)
            and "suite_routes" in row]


def _route_match(name: str | None) -> tuple[str, Any] | None:
    """The route row a forecast of ``name`` runs: the suite's default pin set, by the forecast door's own rule.

    THE BREAKAGE THIS PREVENTS (0.7.13): these verbs took the first row that routes the name, so ``physics resolve
    --physics-suite hrrrv5`` reported ``mpasphys_rrfs`` while the forecast ran ``mpasphys_rrfs_44c0849``."""
    if name is None:
        return None
    from .mpasphys.forecast_v842 import suite_route_matches

    matches = suite_route_matches(name)
    return matches[0] if len(matches) == 1 else None


def _mpas_route(table: Any, name: str | None, overrides: Any = None, mode: str | None = None,
                profile: str | None = None) -> Any:
    """What the forecast door runs for this request on an MPAS suite route, or None when it has none.

    The door (forecast_door._run_forecast) calls forecast_v842.native_route first, and a name in a
    provider's ``suite_routes`` runs that provider's driver port (hex-cuda by default) without reaching
    physics_suites.resolve_physics.  Resolving it here with the same function keeps these verbs true to
    the door: before this they judged every MPAS suite on the WOOF-ArWen engine columns, refused
    convection_permitting on the engine-MYNN cloud pairing and named engine or column rows the forecast
    never runs.
    """
    match = _route_match(name)
    if match is None:
        return None
    from .forecast_door import PHYSICS_MODE_DEFAULT
    from .mpasphys.forecast_v842 import native_route

    request = argparse.Namespace(physics_namelist=None, physics_suite=name, physics=list(overrides or ()) or None,
                                 physics_mode=mode, physics_correct_skip=None, physics_default_backend=None,
                                 physics_profile=profile)
    config, _ = native_route(request, default_mode=PHYSICS_MODE_DEFAULT)
    return None if config is None else _route_record(name, config, *match, profile)


def _route_record(name: str, config: Any, key: str, row: Any, profile: str | None = None) -> dict[str, Any]:
    return {
        "route": "mpas_suite",
        "suite": name,
        **({"profile": profile} if profile else {}),
        "native_suite": getattr(config, "native_suite", config.suite),
        "backend_row": key,
        "driver_module": row.get("driver_module", "woof.hex.mpasphys.driver_v842"),
        "default_backend": row["default_backend"],
        "physics_mode": config.mode,
        "corrections_applied": sorted(config.corrections),
        "gaps": [gap.as_dict() for gap in config.gaps],
        "selectors": dict(config.selectors),
        "backends": {slot: str(backend) for slot, backend in config.backends.items()},
        "cpu_slots": [f"{item.slot}={item.scheme}: {item.reason}" for item in config.cpu_slots],
    }


def _list(arguments: argparse.Namespace) -> int:
    from .physics_suites import load_table, mpas_suite_names, resolve_physics, suite_names
    from .species_row import engine_rows_of_one_run

    table = load_table()
    names = suite_names() + mpas_suite_names()
    names += tuple(dict.fromkeys(alias for _, row in _route_providers(table) for alias in row["suite_routes"]
                                 if alias not in names))
    suites = []
    from .physics_guide import row as guide, table_text
    from .physics_default import default_suite
    door_default = default_suite(_mesh_spacing(arguments.mesh))
    for name in names:
        route = None
        try:
            route = _mpas_route(table, name)
            if route is not None:
                verdict = {"runs": True, "seam": "mpas_suite", "backend_row": route["backend_row"],
                           "driver_module": route["driver_module"],
                           "default_backend": route["default_backend"], "physics_mode": route["physics_mode"]}
            else:
                with engine_rows_of_one_run():
                    resolved = resolve_physics(
                        name, mesh=arguments.mesh, nominal_dx_m=_mesh_spacing(arguments.mesh))
                verdict = {"runs": True, "seam": resolved.seam, "backend_row": resolved.backend_row,
                           "convection_request": resolved.convection}
        except ConfigurationRefusal as error:
            verdict = {"runs": False, "refusals": [
                item.line() for item in getattr(error, "refusals", ())] or [str(error)]}
        except ValueError as error:
            verdict = {"runs": False, "refusals": [str(error)]}
        row = next((item for item in table["suites"] if item["name"] == name), None)
        mpas_row = table["mpas_suites"]["suites"].get(name)
        suites.append({
            "name": name,
            "kind": "hex" if row is not None else "MPAS",
            # The hex default (woof.hex.physics_default: MPAS-A's suite for this mesh); arwen_route_default marks
            # the suite the ArWen route takes when only an override names it.
            "default": name == door_default,
            "arwen_route_default": bool(row is not None and row.get("default")),
            "describes": (guide(name) or {}).get("describes") or (row["describes"] if row is not None else None),
            **{word: value for word in ("for", "spacing", "model", "use_instead")
               if (value := (guide(name) or {}).get(word)) is not None},
            "default_for": (guide(name) or {}).get("default"),
            **({"details": row["describes"]} if row is not None else {}),
            "selectors": dict(row["selectors"]) if row is not None
            else dict(mpas_row) if mpas_row is not None
            else dict(route["selectors"]) if route is not None else {},
            **verdict,
        })
    if not getattr(arguments, "json", False):
        print(table_text(suites))
        return 0
    options = {
        key: {value: (f"refused: {item['refused']}" if "refused" in item
                      else "hex rule (decided at the mesh bind)" if not item.get("engine")
                      else "WOOF " + ", ".join(f"{k}={v!r}" for k, v in item["engine"].items()))
              for value, item in rows.items()}
        for key, rows in table["options"].items()
    }
    # What exists is the engine's to say: every implemented option of WOOF's
    # registry, selectable by id or selector value under the same key.
    from . import engine_registry

    registry: dict[str, Any] = {}
    try:
        for key, route in table["engine_selectors"]["selectors"].items():
            if "component" in route:
                registry[key] = {
                    ident: {route["selector"]: option["selectors"][route["selector"]],
                            "label": option.get("label"), "maturity": option.get("maturity")}
                    for ident, option in engine_registry.implemented_options(
                        route["component"]).items()
                    if route["selector"] in option["selectors"]
                }
            else:
                row = engine_registry.parameter_row(route["parameter"]) or {}
                registry[key] = {route["parameter"]: row.get("enum")}
        registry_source = str(engine_registry.engine_root())
        seam_problem = engine_registry.generic_seam_problem()
    except engine_registry.EngineRegistryUnavailable as error:
        registry_source, seam_problem = None, str(error)
    _print({"mesh": arguments.mesh, "suites": suites, "options": options,
            "woof_registry": {"engine": registry_source, "options": registry,
                              "generic_seam_problem": seam_problem},
            "generation_selectors": {
                key: list(row["values"]) for key, row in table["generation_selectors"].items()}})
    return 0


def _resolve(arguments: argparse.Namespace) -> int:
    from .physics_suites import parse_override, resolve_physics

    from .physics_suites import load_table
    from .physics_default import ensure, physics_overrides
    from .global_door import forecast_arg_physics

    # What the forecast door runs: the options given here laid over the default set for the mesh, or the set named.
    flags = ensure([*([f"--physics-suite={arguments.physics_suite}"] if arguments.physics_suite else []),
                    *([f"--physics-mode={arguments.physics_mode}"] if arguments.physics_mode else []),
                    *(f"--physics={item}" for item in arguments.physics or ())], _mesh_spacing(arguments.mesh))
    named = forecast_arg_physics(flags)
    arguments.physics_suite, arguments.physics = named.get("suite"), physics_overrides(flags)
    try:
        route = _mpas_route(load_table(), arguments.physics_suite, arguments.physics, arguments.physics_mode,
                            profile=named.get("profile"))
    except ValueError as error:
        _print({"resolved": False, "refusals": [str(error)]})
        return REFUSED_EXIT
    if route is not None:
        _print({"resolved": True, **route})
        return 0
    try:
        overrides = dict(parse_override(text) for text in arguments.physics or ())
        resolved = resolve_physics(
            arguments.physics_suite, overrides, mesh=arguments.mesh,
            nominal_dx_m=_mesh_spacing(arguments.mesh))
    except ConfigurationRefusal as error:
        _print({"resolved": False, "refusals": [
            {"option": item.knob, "value": item.value, "reason": item.reason,
             "follow_up": item.follow_up}
            for item in getattr(error, "refusals", ())] or [str(error)]})
        return REFUSED_EXIT
    _print({"resolved": True, **resolved.receipt()})
    return 0


def _import_on_the_mpas_route(namelist: Any) -> dict[str, Any] | None:
    """The verdict of a namelist whose ``config_physics_suite`` is one of MPAS's own, by the forecast's own rules.

    THE BREAKAGE THIS PREVENTS (0.7.13): this verb judged every namelist on hex's column suites, so MPAS-A 8.4.2's own
    ``mesoscale_reference`` and ``convection_permitting`` namelists were refused (``config_microp_re`` must be true, no
    ``cld_fraction`` with MYNN) while ``woof hex forecast --physics-namelist`` ran the same files unchanged. The
    forecast resolves such a file with :func:`woof.hex.mpasphys.forecast_v842.native_route`; so does this.
    """
    from pathlib import Path

    from .config import parse_fortran_namelist
    from .config_v841 import V841DryDycoreConfig
    from .config import _V841_DYCORE_BINDINGS
    from .forecast_door import PHYSICS_MODE_DEFAULT
    from .mpasphys.config_v842 import NativeMpasDycoreConfigV842
    from .mpasphys.forecast_v842 import cpu_slot_refusal, native_route
    from .mpasphys.resident_v842 import ported_route_refusal
    from .physics_namelist import _CALENDAR
    from .physics_suites import load_table

    path = Path(namelist)
    groups = parse_fortran_namelist(path.read_text(encoding="utf-8", errors="replace"))
    options = {str(key).casefold(): value for key, value in dict(groups.get("physics") or {}).items()}
    suite = options.get("config_physics_suite")
    match = _route_match(str(suite).strip()) if suite is not None else None
    if match is None:
        return None
    key, row = match
    request = argparse.Namespace(physics_namelist=path, physics_suite=None, physics=None, physics_mode=None,
                                 physics_correct_skip=None, physics_default_backend=None)
    refusals, config = [], None
    try:
        config, _text = native_route(request, default_mode=PHYSICS_MODE_DEFAULT)
        refusals = [text for text in (ported_route_refusal(config), cpu_slot_refusal(request, config)) if text][:1]
    except (ConfigurationRefusal, ValueError) as error:
        refusals = [str(error)]
    spec = load_table()["namelist"]
    outside = {name.casefold(): why for name, why in spec["outside_groups"].items()}
    ignored = {name.casefold(): why for name, why in spec["dycore_ignored"].items()}
    dycore = {name.casefold() for name in spec["dycore_groups"]} | {"development"}
    carried = set(NativeMpasDycoreConfigV842.__dataclass_fields__) | set(V841DryDycoreConfig.__dataclass_fields__)
    dispositions = []
    for group, values in groups.items():
        for option, value in values.items():
            name = option.casefold()
            if group in outside:
                status, detail = "outside", outside[group]
            elif name in _CALENDAR:
                status, detail = "outside", "the run's calendar: the forecast takes it from --start-time and --hours"
            elif name in ignored:
                status, detail = "ignored", ignored[name]
            elif group in dycore:
                binding = _V841_DYCORE_BINDINGS.get(name)
                held = (binding.attribute if binding is not None else name) in carried
                status, detail = ("dycore", "the dynamics run this value") if held else (
                    "not read", "the GPU dynamics have no such option and run MPAS's default for it")
            else:
                status, detail = "admitted", "read as MPAS-A reads it, by the MPAS physics this suite runs"
            dispositions.append({"group": group, "option": option, "value": value, "status": status, "detail": detail})
    return {
        "admitted": not refusals,
        "suite": str(suite).strip(),
        "physics": None if config is None else _route_record(str(suite).strip(), config, key, row),
        "refusals": [{"reason": text} for text in refusals],
        "dispositions": dispositions,
    }


def _import(arguments: argparse.Namespace) -> int:
    from .physics_namelist import read_physics_namelist

    route = _import_on_the_mpas_route(arguments.namelist)
    if route is not None:
        _print(route)
        return 0 if route["admitted"] else REFUSED_EXIT
    result = read_physics_namelist(arguments.namelist, mesh=arguments.mesh)
    _print(result.report())
    return 0 if result.admitted else REFUSED_EXIT


def add_physics_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "physics",
        help="list, resolve and import named physics suites (no GPU)",
        description=(
            "The physics a forecast runs is a named suite plus overrides, read "
            "from one table (data/profiles/mpas-physics-suites.v1.json). These "
            "verbs answer, on the host, what `woof hex forecast` would run for "
            "the same flags."
        ),
    )
    verbs = parser.add_subparsers(dest="physics_verb", required=True)
    listing = verbs.add_parser("list", help="every suite in plain words: what it is for, its spacing, its source model")
    listing.add_argument("--json", action="store_true",
                         help="every suite, scheme, engine option and refusal, for a program to read")
    listing.add_argument("--mesh", default=None,
                         help="a registered mesh row, for suites with per-mesh selectors")
    listing.set_defaults(handler=_list)
    resolve = verbs.add_parser("resolve", help="what one request runs")
    resolve.add_argument("--physics-suite", default=None, metavar="NAME")
    resolve.add_argument("--physics", action="append", default=None, metavar="KEY=VALUE")
    resolve.add_argument("--mesh", default=None)
    resolve.add_argument("--physics-mode", choices=("correct", "exact"), default=None,
                         help="as on the forecast door: an MPAS suite route runs correct unless exact is named")
    resolve.set_defaults(handler=_resolve)
    importer = verbs.add_parser("import", help="a namelist.atmosphere, option by option")
    importer.add_argument("namelist", metavar="NAMELIST")
    importer.add_argument("--mesh", default=None)
    importer.set_defaults(handler=_import)
