# SPDX-License-Identifier: Apache-2.0
"""The state-edit set of ``woof hex hillclimb edit``: its JSON Schema, its checks and its canonical hash.

The schema is data (``data/hillclimb-edit-set.schema.v1.json``) and the only description of the format: the command
validates against it with the small JSON Schema reader below (the keywords that file uses), then applies the checks a
schema cannot state (one moisture amount, a layer's order, the history cadence, the suite's physics constants).
``woof hex hillclimb edit --print-schema`` prints the file, so a caller can vendor it byte for byte.

Experimental, off by default: nothing here is read unless ``hillclimb edit`` is typed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

from ..errors import MpasPortError

SCHEMA_ID = "gpuwm-hex.hillclimb-edit-set/v1"
RECEIPT_SCHEMA = "gpuwm-hex.hillclimb-edit-receipt/v1"
EDITS_SCHEMA = "gpuwm-hex.hillclimb-member-edits/v1"
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "data" / "hillclimb-edit-set.schema.v1.json"
#: Edits of the start state (t0, or the restart hour's dycore state) and edits of the model.
START_KINDS = ("thermal", "moisture", "vortex", "shift", "sst")
MODEL_KINDS = ("physics",)
CONTROL = "control"
MOISTURE_AMOUNTS = ("scale", "delta_rh", "delta_g_per_kg")


class EditRefusal(MpasPortError):
    """An edit set (or one edit) the command will not run, refused by name before any card is used."""


def schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def schema_text() -> str:
    return SCHEMA_PATH.read_text(encoding="utf-8")


def canonical_json(value: Any) -> str:
    """The one text of a JSON value that hashes are taken over: sorted keys, no spaces, UTF-8 as is."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------ the schema reader
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is_type(value: Any, name: str) -> bool:
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, _TYPES[name])


def _resolve(node: Mapping[str, Any], root: Mapping[str, Any]) -> Mapping[str, Any]:
    while "$ref" in node:
        ref = node["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"schema reference {ref} is not local")
        target: Any = root
        for part in ref[2:].split("/"):
            target = target[part]
        node = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
    return node


def schema_errors(value: Any, node: Mapping[str, Any], root: Mapping[str, Any], path: str = "$") -> list[str]:
    """Every way ``value`` breaks ``node`` (the keywords the edit-set schema uses), as ``path: words``."""
    node = _resolve(node, root)
    errors: list[str] = []
    if "type" in node:
        names = node["type"] if isinstance(node["type"], list) else [node["type"]]
        if not any(_is_type(value, n) for n in names):
            return [f"{path}: is {type(value).__name__}, not {' or '.join(names)}"]
    if "const" in node and value != node["const"]:
        return [f"{path}: must be {json.dumps(node['const'])}"]
    if "enum" in node and value not in node["enum"]:
        return [f"{path}: {json.dumps(value)} is not one of {json.dumps(node['enum'])}"]
    if "not" in node and not schema_errors(value, node["not"], root, path):
        errors.append(f"{path}: {json.dumps(value)} is not allowed here")
    if "oneOf" in node:
        results = [schema_errors(value, branch, root, path) for branch in node["oneOf"]]
        passing = [r for r in results if not r]
        if len(passing) > 1:
            errors.append(f"{path}: matches more than one form")
        elif not passing:
            # The branch whose "kind" (or single required key) the value names is the one to report.
            named = None
            for branch, result in zip(node["oneOf"], results):
                branch = _resolve(branch, root)
                kind = ((branch.get("properties") or {}).get("kind") or {}).get("const")
                keys = branch.get("required") or []
                if isinstance(value, dict) and (kind is not None and value.get("kind") == kind
                                                or kind is None and len(keys) == 1 and keys[0] in value):
                    named = result
            errors += named if named is not None else [f"{path}: matches none of its forms ("
                                                       + "; ".join(r[0] for r in results if r) + ")"]
    if isinstance(value, dict):
        for key in node.get("required", ()):
            if key not in value:
                errors.append(f"{path}: {key} is required")
        props = node.get("properties", {})
        extra = node.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                errors += schema_errors(item, props[key], root, f"{path}.{key}")
            elif extra is False:
                errors.append(f"{path}: {key} is not a field here (fields: {', '.join(sorted(props))})")
            elif isinstance(extra, dict):
                errors += schema_errors(item, extra, root, f"{path}.{key}")
        if "minProperties" in node and len(value) < node["minProperties"]:
            errors.append(f"{path}: needs at least {node['minProperties']} entries")
    if isinstance(value, list):
        if "minItems" in node and len(value) < node["minItems"]:
            errors.append(f"{path}: needs at least {node['minItems']} items")
        if "maxItems" in node and len(value) > node["maxItems"]:
            errors.append(f"{path}: at most {node['maxItems']} items")
        if "items" in node:
            for index, item in enumerate(value):
                errors += schema_errors(item, node["items"], root, f"{path}[{index}]")
    if isinstance(value, str):
        if "maxLength" in node and len(value) > node["maxLength"]:
            errors.append(f"{path}: longer than {node['maxLength']} characters")
        if "pattern" in node and not re.search(node["pattern"], value):
            errors.append(f"{path}: {json.dumps(value)} does not match {node['pattern']}")
    if _is_type(value, "number"):
        if "minimum" in node and value < node["minimum"]:
            errors.append(f"{path}: {value} is below {node['minimum']}")
        if "maximum" in node and value > node["maximum"]:
            errors.append(f"{path}: {value} is above {node['maximum']}")
        if "exclusiveMinimum" in node and value <= node["exclusiveMinimum"]:
            errors.append(f"{path}: {value} must be above {node['exclusiveMinimum']}")
    return errors


# ------------------------------------------------------------------------------------------------ defaults and checks
BASE_DEFAULTS = {"mesh": "global-60km", "source": "gfs", "suite": "gfs_v17", "hours": 120.0,
                 "history_every_hours": 6.0, "forecast_args": []}
PRODUCT_DEFAULTS = {"every_hours": 24.0, "maps": ["mslp", "z500", "precip", "t2m", "track"], "view": "both"}
BALANCE_DEFAULTS = {"policy": "warn", "max_excess_hpa_per_h": 1.0, "max_ratio": 2.0}
NOISE_DEFAULTS = {"member": "auto", "rings": 2}
#: The noise twin's member name, and the member count from which "auto" runs it (one extra forecast beside two or
#: more members; beside one it would add half the set's cost again).
NOISE = "noise"
NOISE_AUTO_MEMBERS = 2
EDIT_DEFAULTS = {
    "thermal": {"balance": "balanced", "anchor": "surface"},
    "moisture": {"balance": "balanced", "anchor": "surface", "max_rh": 1.0},
    "vortex": {"vmax_ms": 25.0, "radius_km": 100.0, "outer_radius_km": 800.0, "top_hpa": 250.0, "search_km": 300.0},
    "shift": {}, "sst": {}, "physics": {},
}


def shift_area_ratio(edit: Mapping[str, Any]) -> float:
    """The smallest area ratio of a shift's mapping (1 is a rigid move; at or below 0 the field folds over itself):
    1 - D max|w'| for a move D whose weight w falls as cos squared over the taper L, max|w'| = pi / (2 L)."""
    full = edit_with_defaults(edit)
    region = full["region"]
    taper_km = float((region.get("circle") or region.get("box"))["taper_km"])
    move = math.hypot(float(full["east_km"]), float(full["north_km"]))
    if taper_km <= 0.0:
        return 1.0 if move == 0.0 else -math.inf
    return 1.0 - math.pi * move / (2.0 * taper_km)


def edit_with_defaults(edit: Mapping[str, Any]) -> dict[str, Any]:
    out = {**EDIT_DEFAULTS.get(edit.get("kind"), {}), **copy.deepcopy(dict(edit))}
    for key in ("region", "search"):
        region = out.get(key)
        if isinstance(region, dict) and "circle" in region:
            circle = dict(region["circle"])
            circle.setdefault("taper_km", 0.5 * float(circle["radius_km"]))
            out[key] = {"circle": circle}
        elif isinstance(region, dict) and "box" in region:
            box = dict(region["box"])
            box.setdefault("taper_km", 250.0)
            out[key] = {"box": box}
    if isinstance(out.get("layer"), dict):
        out["layer"] = {"taper_hpa": 50.0, **out["layer"]}
    return out


def with_defaults(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The spec with every default written in (the receipt records this form beside the spec as given)."""
    out = copy.deepcopy(dict(spec))
    out["base"] = {**BASE_DEFAULTS, **dict(out.get("base") or {})}
    out.setdefault("restart_at", None)
    out.setdefault("devices", None)
    out["products"] = {**PRODUCT_DEFAULTS, **dict(out.get("products") or {})}
    out["balance"] = {**BALANCE_DEFAULTS, **dict(out.get("balance") or {})}
    out.setdefault("aim", None)
    out["noise"] = {**NOISE_DEFAULTS, **dict(out.get("noise") or {})}
    out["members"] = [{**m, "edits": [edit_with_defaults(e) for e in m.get("edits", [])]} for m in out["members"]]
    return out


def edit_member_count(spec: Mapping[str, Any]) -> int:
    """The members a set runs beside its control: its own, and the aim's proposal when the aim adds it."""
    aim = spec.get("aim") or {}
    return len(spec["members"]) + (1 if aim.get("add_member") else 0)


def noise_runs(spec: Mapping[str, Any]) -> bool:
    """Whether the set runs the noise twin (spec with defaults): noise.member on, or auto with two or more members."""
    mode = (spec.get("noise") or {}).get("member", NOISE_DEFAULTS["member"])
    return mode == "on" or (mode == "auto" and edit_member_count(spec) >= NOISE_AUTO_MEMBERS)


def forecast_names(spec: Mapping[str, Any]) -> list[str]:
    """Every forecast the set runs, in order (what a quote counts): the control, the members, the aim's member when
    it adds one, and the noise twin when it runs."""
    aim = spec.get("aim") or {}
    names = [CONTROL, *(m["name"] for m in spec["members"])]
    if aim.get("add_member"):
        names.append("aimed")
    if noise_runs(spec):
        names.append(NOISE)
    return names


def _whole_multiple(value: float, step: float) -> bool:
    ratio = float(value) / float(step)
    return abs(ratio - round(ratio)) < 1e-9


def physics_constant_refusals(edit: Mapping[str, Any], suite: str | None) -> list[str]:
    """A physics edit's constants against the base suite: each must be in hex's constant table, and the suite must
    run the scheme the constant lives in (a constant the suite does not run would be read by nothing, so the member
    would be the control under another name)."""
    from ..ad.params import BY_NAME
    out = []
    families_run = suite_constant_families(suite)
    for name in sorted(edit.get("multipliers") or {}):
        constant = BY_NAME.get(name)
        if constant is None:
            out.append(f"physics constant {name!r} is not in hex's constant table (woof hex param-grad --help; "
                       f"names: {', '.join(sorted(BY_NAME))})")
        elif constant.family not in families_run:
            out.append(f"physics constant {name} lives in {constant.scheme}, which suite {suite} does not run "
                       f"(hex's constant table reaches the MPAS-route schemes; suite {suite} runs "
                       f"{', '.join(sorted(families_run)) or 'none of them'})")
    return out


#: Selector -> the constant family hex's parameter path rewrites (woof.hex.mpasphys.ad_params_override), for the
#: MPAS-route suites, whose modules carry the patch.
_FAMILY_SELECTORS = {"mynnsfc": ("config_sfclayer_scheme", "sf_mynnsfclay"),
                     "mynnedmf": ("config_pbl_scheme", "bl_mynnedmf"),
                     "ugwp": ("config_gwdo_scheme", "bl_ugwp_gwdo")}


def suite_constant_families(suite: str | None) -> set[str]:
    from .. import physics_suites
    if suite is None or suite not in physics_suites.mpas_suite_names():
        return set()
    try:
        selectors = physics_suites.suite_selectors(suite)
    except Exception:  # noqa: BLE001 - an unknown suite carries no constants; the forecast door names it
        return set()
    return {family for family, (key, value) in _FAMILY_SELECTORS.items() if selectors.get(key) == value}


def validate_edit(edit: Mapping[str, Any], track: str = "start", *, suite: str | None = None) -> list[str]:
    """Refusals for one edit object, empty when it is legal on ``track``.

    track "start": an edit of the case's start state, computable from the start alone (thermal, moisture, vortex,
    shift, sst); a physics edit changes the model and is refused there.  track "model": physics edits only.  With
    ``suite`` a physics edit's constants are checked against that suite's schemes."""
    root = schema()
    errors = schema_errors(edit, root["$defs"]["edit"], root, "$")
    if errors:
        return errors
    kind = edit["kind"]
    if track == "start" and kind in MODEL_KINDS:
        return [f"a {kind} edit changes the model, not the start state; it is not a start edit"]
    if track == "model" and kind not in MODEL_KINDS:
        return [f"a {kind} edit changes the start state; on the model track only physics edits are taken"]
    if track not in ("start", "model", "any"):
        return [f"track {track!r} is not start, model or any"]
    out = []
    full = edit_with_defaults(edit)
    if kind == "moisture":
        given = [k for k in MOISTURE_AMOUNTS if k in edit]
        if len(given) != 1:
            out.append(f"a moisture edit takes exactly one of {', '.join(MOISTURE_AMOUNTS)} (given: "
                       f"{', '.join(given) or 'none'})")
    if "layer" in full and float(full["layer"]["bottom_hpa"]) <= float(full["layer"]["top_hpa"]):
        out.append(f"layer bottom_hpa {full['layer']['bottom_hpa']} must be greater than top_hpa "
                   f"{full['layer']['top_hpa']} (pressure falls upward)")
    region = full.get("region") or {}
    if "box" in region and float(region["box"]["south"]) >= float(region["box"]["north"]):
        out.append("box south must be below north")
    if kind == "vortex":
        if full["action"] == "insert" and float(full["outer_radius_km"]) <= 2.0 * float(full["radius_km"]):
            out.append(f"outer_radius_km {full['outer_radius_km']} must be more than twice radius_km "
                       f"{full['radius_km']}: the wind must fall off before the vortex ends")
        if full["action"] == "insert" and float(full["vmax_ms"]) == 0.0:
            out.append("vmax_ms 0 inserts nothing")
    if kind == "shift" and float(full["east_km"]) == 0.0 and float(full["north_km"]) == 0.0:
        out.append("a shift of 0 km moves nothing")
    elif kind == "shift" and shift_area_ratio(full) <= 0.0:
        # THE BREAKAGE THIS PREVENTS (60 km gfs_v17, 18 Dec 2026): a 300 km move over a 300 km taper reads two points
        # of the taper from one upstream point and folds the field over itself; the moved column jolted its first
        # hour at 10.4 hPa/h against the control's 1.8.
        move = math.hypot(float(full["east_km"]), float(full["north_km"]))
        region = full["region"]
        taper_km = float((region.get("circle") or region.get("box"))["taper_km"])
        out.append(f"a {move:g} km shift over a {taper_km:g} km taper folds the field over itself: give the region a "
                   f"taper_km above {math.pi / 2 * move:.0f} (about {math.pi * move:.0f} keeps every gradient within "
                   f"twice its own)")
    if kind == "physics" and suite is not None:
        out += physics_constant_refusals(full, suite)
    return out


def semantic_errors(spec: Mapping[str, Any]) -> list[str]:
    """The checks the schema cannot state, on the spec with its defaults."""
    out = []
    base = spec["base"]
    hours, every = float(base["hours"]), float(base["history_every_hours"])
    if not _whole_multiple(hours, every):
        out.append(f"base.history_every_hours {every:g} does not divide base.hours {hours:g}")
    if not _whole_multiple(every * 60.0, 1.0):
        out.append(f"base.history_every_hours {every:g} is not a whole number of minutes")
    restart = spec.get("restart_at")
    if restart:
        if not _whole_multiple(float(restart), every):
            out.append(f"restart_at {restart:g} is not a whole multiple of base.history_every_hours {every:g} "
                       "(the restart resumes from a history time)")
        if float(restart) >= hours:
            out.append(f"restart_at {restart:g} is not before the end of the run ({hours:g} h)")
    names = [m["name"] for m in spec["members"]]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        out.append(f"member names repeat: {', '.join(repeated)}")
    products = spec["products"]
    if float(products["every_hours"]) < every or not _whole_multiple(float(products["every_hours"]), every):
        out.append(f"products.every_hours {products['every_hours']:g} must be a whole multiple of "
                   f"base.history_every_hours {every:g}")
    for member in spec["members"]:
        if not member["edits"] and "recipe" not in member:
            out.append(f"member {member['name']}: give at least one edit or a recipe")
        if "recipe" in member:
            from . import bench, ml
            try:
                candidate = bench.load_recipe(member["recipe"])
                if not candidate.options or candidate.start is not None:
                    raise ValueError("supply a nonempty model recipe and put state edits on the member")
                if base["suite"] != "gfs_v17":
                    raise ValueError("the benchmark recipe specifies the gfs_v17 physics suite")
                if restart:
                    raise ValueError("a model recipe needs the original start for its features and full trajectory")
                if candidate.track == "ml":
                    ml.resolve(ml.settings(candidate.options))
            except (OSError, ValueError, RuntimeError) as exc:
                out.append(f"member {member['name']}: {exc}")
        kinds = [e["kind"] for e in member["edits"]]
        if kinds.count("physics") > 1:
            out.append(f"member {member['name']}: one physics edit per member (put every multiplier in it)")
        for index, edit in enumerate(member["edits"]):
            for words in validate_edit(edit, "any", suite=base["suite"]):
                out.append(f"member {member['name']} edit {index} ({edit.get('kind')}): {words}")
            if restart and edit["kind"] == "sst":
                out.append(f"member {member['name']} edit {index}: an sst edit with restart_at: the restart "
                           "carries the surface state from the checkpoint and replaces only the dycore state, "
                           "so the patch would not reach the run; put sst edits at the start (restart_at null)")
    aim = spec.get("aim")
    if aim:
        kind = (aim.get("edit") or {}).get("kind")
        if kind not in ("thermal", "moisture"):
            out.append("aim.edit.kind must be thermal or moisture")
        else:
            out += [f"aim.edit: {words}" for words in validate_edit(aim["edit"], "start")]
            if "circle" not in (aim["edit"].get("region") or {}):
                out.append("aim.edit needs a circle region: the aim moves its centre")
            from .edit_aim import window_refusals
            out += window_refusals(spec)
        if "aimed" in names and aim.get("add_member"):
            out.append("a member is named aimed, the name aim.add_member gives its proposal")
    if NOISE in names and noise_runs(spec):
        out.append(f"a member is named {NOISE}, the name of the noise twin (rename the member, or set noise.member "
                   "off)")
    return out


def check_spec(spec: Any) -> dict[str, Any]:
    """The spec with its defaults, or :class:`EditRefusal` naming every problem."""
    if not isinstance(spec, dict):
        raise EditRefusal("the edit set is not a JSON object")
    root = schema()
    errors = schema_errors(spec, root, root)
    if errors:
        raise EditRefusal("the edit set does not match " + SCHEMA_ID + ": " + "; ".join(errors[:12])
                          + (f"; and {len(errors) - 12} more" if len(errors) > 12 else ""))
    full = with_defaults(spec)
    errors = semantic_errors(full)
    if errors:
        raise EditRefusal("; ".join(errors))
    return full


def load_spec(path: Path | str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the spec as given, the spec with defaults), or :class:`EditRefusal`."""
    try:
        given = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise EditRefusal(f"--spec {path} cannot be read: {error}") from None
    except json.JSONDecodeError as error:
        raise EditRefusal(f"--spec {path} is not JSON: {error}") from None
    return given, check_spec(given)


__all__ = ["SCHEMA_ID", "RECEIPT_SCHEMA", "EditRefusal", "schema", "schema_text", "canonical_json",
           "canonical_sha256", "schema_errors", "with_defaults", "edit_with_defaults", "validate_edit",
           "semantic_errors", "check_spec", "load_spec", "START_KINDS", "MODEL_KINDS", "CONTROL", "NOISE",
           "noise_runs", "forecast_names", "edit_member_count"]
