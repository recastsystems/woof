# SPDX-License-Identifier: Apache-2.0
"""The hill-climb recipe: option values on top of the bench's default, validated and hashed canonically.

    {"schema": "gpuwm-hex-hillclimb-recipe/1",
     "bench": "hex-gfs_v17-60km",
     "base": "default",
     "options": {"forecast.dt": 300, "mult.theta": 0.98, "env.WOOF_HEX_FAST_WAVE5": "1"},
     "start": null | {"source": "gfs", "cycling": "cold", "recentre_every_h": null, "correction": null,
                      "edits": null | [<hillclimb edit's edit objects>]},
     "note": "free text, not hashed"}

Option ids are rows of the generated catalogue (:mod:`.options`).  A recipe is canonicalised before it is hashed:
options at their default are dropped, a number is written as its option's type (``1`` and ``1.0`` hash alike for a
float option), ``start`` keys at their default are dropped and a start left empty is ``null``, ``note`` is left out,
and the JSON is written with sorted keys and no spaces.  ``recipe_id`` is ``"r-"`` and the first 16 hex digits of
the SHA-256 of that text, so the same recipe always has the same id.

    woof hex hillclimb validate RECIPE.json      exit 0 valid, 3 refused (each refusal printed)
    woof hex hillclimb hash RECIPE.json          the recipe_id and the canonical text
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from . import options as O

SCHEMA_ID = O.RECIPE_SCHEMA_ID
BENCH = O.BENCH
#: The start block's defaults (the bench core's frozen start: GFS's analysis, a cold start, no correction, no edit).
START_DEFAULTS: dict[str, Any] = {"source": "gfs", "cycling": "cold", "recentre_every_h": None, "correction": None,
                                  "edits": None}
CYCLING = ("cold", "cold+correction", "warm-cycled", "warm-recentred")
RECENTRE_HOURS = (12, 24)
#: Start sources whose analysis at t0 is made with observations after t0 (a reanalysis's assimilation window runs past
#: its analysis time): refused, as future data.
FUTURE_DATA_SOURCES = ("era5", "era5-cds")
_TOP_KEYS = ("schema", "bench", "base", "options", "start", "note")


class RecipeError(ValueError):
    """A recipe the bench refuses; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def start_sources() -> list[str]:
    """Init-source rows with a gfs_v17 global start (data/init-sources.v1.json), the start block's sources."""
    from importlib import resources

    table = json.loads(resources.files("woof.hex").joinpath("data/init-sources.v1.json").read_text(encoding="utf-8"))
    return sorted(row["id"] for row in table["sources"] if (row.get("gfs_v17_start") or {}).get("row"))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _normalise(row: Mapping[str, Any], value: Any) -> Any:
    """A value written as its option's type; raises ValueError when it is not one."""
    kind = row["kind"]
    if kind == "bool":
        if isinstance(value, bool):
            return value
        raise ValueError(f"wants true or false, got {value!r}")
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value):
            raise ValueError(f"wants a whole number, got {value!r}")
        return int(value)
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"wants a finite number, got {value!r}")
        return float(value)
    if kind == "list":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"wants a list of strings, got {value!r}")
        return list(value)
    if row["id"].startswith("env."):
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(int(value)) if float(value) == int(value) else repr(float(value))
        if isinstance(value, str):
            return value
        raise ValueError(f"wants a string, got {value!r}")
    if kind == "enum":
        choices = row.get("values") or row.get("choices") or []
        if value in choices:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            for choice in choices:
                if isinstance(choice, (int, float)) and float(choice) == float(value):
                    return choice
        raise ValueError(f"wants one of {choices}, got {value!r}")
    if isinstance(value, float) and value.is_integer():
        return int(value)   # a string-typed flag that takes seconds (--dt 300): 300 and 300.0 are one value
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return value
    raise ValueError(f"wants a string or number, got {value!r}")


def _check_value(row: Mapping[str, Any], value: Any) -> str | None:
    values = row.get("values")
    if values is not None and value not in values and not (
            isinstance(value, (int, float)) and any(float(v) == float(value) for v in values
                                                     if isinstance(v, (int, float)))):
        return f"{row['id']}={value!r}: the bench allows {values}"
    rng = row.get("range")
    if isinstance(rng, list) and isinstance(value, (int, float)) and not isinstance(value, bool):
        if not rng[0] <= value <= rng[1]:
            return f"{row['id']}={value!r}: outside the bench's range [{rng[0]}, {rng[1]}]"
    if rng == "positive" and isinstance(value, (int, float)) and value < 0:
        return f"{row['id']}={value!r}: must not be negative"
    return None


def _canonical_start(start: Any, problems: list[str]) -> dict[str, Any] | None:
    if start is None:
        return None
    if not isinstance(start, Mapping):
        problems.append(f"start must be null or an object, got {type(start).__name__}")
        return None
    unknown = sorted(set(start) - set(START_DEFAULTS))
    if unknown:
        problems.append(f"start: unknown keys {unknown} (known: {sorted(START_DEFAULTS)})")
    out = {k: start[k] for k in START_DEFAULTS if k in start and start[k] != START_DEFAULTS[k]}
    if "edits" in out and out["edits"] == []:
        del out["edits"]
    source = out.get("source", START_DEFAULTS["source"])
    try:
        sources = start_sources()
    except (OSError, KeyError, ValueError):
        sources = [START_DEFAULTS["source"]]
    if source not in sources:
        problems.append(f"start.source={source!r}: not an init-source row with a gfs_v17 global start {sources}")
    elif source in FUTURE_DATA_SOURCES:
        problems.append(f"start.source={source!r}: a reanalysis, whose analysis at t0 uses observations after t0 "
                        "(future data)")
    cycling = out.get("cycling", START_DEFAULTS["cycling"])
    if cycling not in CYCLING:
        problems.append(f"start.cycling={cycling!r}: one of {list(CYCLING)}")
    if "recentre_every_h" in out:
        if cycling != "warm-recentred":
            problems.append("start.recentre_every_h is a word of cycling 'warm-recentred' only")
        elif out["recentre_every_h"] not in RECENTRE_HOURS:
            problems.append(f"start.recentre_every_h: one of {list(RECENTRE_HOURS)}")
    if cycling == "warm-recentred" and "recentre_every_h" not in out:
        problems.append("start.cycling 'warm-recentred' needs recentre_every_h (12 or 24)")
    if "correction" in out:
        if not isinstance(out["correction"], Mapping) or not out["correction"].get("engine"):
            problems.append("start.correction must be null or an object naming its engine")
        elif cycling not in ("cold+correction", "warm-cycled", "warm-recentred"):
            problems.append("start.correction needs cycling 'cold+correction' or a warm mode")
    if cycling == "cold+correction" and "correction" not in out:
        problems.append("start.cycling 'cold+correction' needs a correction")
    edits = out.get("edits")
    if edits is not None:
        if not isinstance(edits, list) or not all(isinstance(e, Mapping) for e in edits):
            problems.append("start.edits must be a list of edit objects (hillclimb edit's $defs/edit)")
        else:
            try:
                from . import edit as E   # hillclimb edit's own check, when its module is in this build
            except ImportError:
                E = None
            check = getattr(E, "validate_edit", None)
            for index, item in enumerate(edits):
                for refusal in (check(item, track="start") if check else ()):
                    problems.append(f"start.edits[{index}]: {refusal}")
    return out or None


@dataclass(frozen=True)
class Recipe:
    """A validated, canonical recipe."""

    options: dict[str, Any]
    start: dict[str, Any] | None = None
    note: str = ""
    schema: str = SCHEMA_ID
    bench: str = BENCH
    base: str = "default"
    problems: tuple[str, ...] = field(default=(), compare=False)

    def canonical_doc(self) -> dict[str, Any]:
        return {"schema": self.schema, "bench": self.bench, "base": self.base, "options": dict(self.options),
                "start": None if self.start is None else dict(self.start)}

    def canonical(self) -> str:
        return canonical_json(self.canonical_doc())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    @property
    def recipe_id(self) -> str:
        return "r-" + self.sha256[:16]

    @property
    def track(self) -> str:
        """The competition track: "model" when the start is the default, else "start"."""
        if any(k.startswith("ml.") for k in self.options):
            return "ml"
        return "model" if self.start is None else "start"

    competition = track

    def _start(self, key: str) -> Any:
        return (self.start or {}).get(key, START_DEFAULTS[key])

    @property
    def start_source(self) -> str:
        return self._start("source")

    @property
    def cycling(self) -> str:
        return self._start("cycling")

    @property
    def recentre_every_h(self) -> int | None:
        return self._start("recentre_every_h")

    @property
    def correction(self) -> dict[str, Any] | None:
        return self._start("correction")

    @property
    def edits(self) -> list[dict[str, Any]] | None:
        return self._start("edits")

    def apply(self) -> dict[str, Any]:
        return O.apply(self.options)

    def map_state(self, mapping, frame, background, *, member=0):
        """Map a physical AI frame through the bridge, preserving the caller's autograd graph."""
        form = self.options.get("ml.form")
        if form not in ("ai-start", "ai-boundary", "hybrid"):
            raise ValueError("choose ml.form ai-start, ai-boundary or hybrid to use an AI state")
        return mapping.to_hex(frame, background, member=member,
                              fraction=self.options.get("ml.state_fraction", 1.0))

    def map_boundaries(self, mapping, frames, background, *, member=0):
        """Map ordered (seconds, frame) boundary pairs for a regional bridge layer."""
        if self.options.get("ml.form") not in ("ai-boundary", "hybrid"):
            raise ValueError("boundary frames need ml.form ai-boundary or hybrid")
        output = []
        for seconds, frame in frames:
            if not math.isfinite(seconds) or seconds < 0 or (output and seconds <= output[-1][0]):
                raise ValueError("boundary times must increase from a nonnegative offset")
            output.append((seconds, self.map_state(mapping, frame, background, member=member)))
        if not output:
            raise ValueError("no boundary frames supplied")
        return output

    def forecast_args(self) -> list[str]:
        return list(self.apply()["forecast_args"])

    def global_args(self) -> list[str]:
        return list(self.apply()["global_args"])

    def env(self) -> dict[str, str]:
        return dict(self.apply()["env"])

    def to_json(self) -> dict[str, Any]:
        doc = self.canonical_doc()
        if self.note:
            doc["note"] = self.note
        return doc

    def with_options(self, changes: Mapping[str, Any], note: str = "") -> "Recipe":
        merged = {**self.options, **changes}
        return load({**self.to_json(), "options": merged, "note": note or self.note})


def parse(doc: Mapping[str, Any], catalogue: Mapping[str, Mapping[str, Any]] | None = None) -> Recipe:
    """A Recipe from its JSON object, with every refusal collected in ``problems`` (none: valid)."""
    rows = O.catalogue() if catalogue is None else catalogue
    problems: list[str] = []
    if not isinstance(doc, Mapping):
        raise RecipeError([f"a recipe is a JSON object, got {type(doc).__name__}"])
    unknown = sorted(set(doc) - set(_TOP_KEYS))
    if unknown:
        problems.append(f"unknown keys {unknown} (a recipe has {list(_TOP_KEYS)})")
    if doc.get("schema", SCHEMA_ID) != SCHEMA_ID:
        problems.append(f"schema {doc.get('schema')!r} is not {SCHEMA_ID!r}")
    if doc.get("bench", BENCH) != BENCH:
        problems.append(f"bench {doc.get('bench')!r} is not {BENCH!r}")
    if doc.get("base", "default") != "default":
        problems.append("base must be 'default'")
    given = doc.get("options") or {}
    if not isinstance(given, Mapping):
        problems.append("options must be an object of option id -> value")
        given = {}
    canonical: dict[str, Any] = {}
    for option_id in sorted(given):
        row = rows.get(option_id)
        if row is None:
            problems.append(f"{option_id}: not an option of the catalogue (woof hex hillclimb options)")
            continue
        if not row["allowed"]:
            problems.append(f"{option_id}: not allowed on this bench: {row['why']}")
            continue
        try:
            value = _normalise(row, given[option_id])
        except ValueError as error:
            problems.append(f"{option_id}: {error}")
            continue
        refusal = _check_value(row, value)
        if refusal:
            problems.append(refusal)
            continue
        default = row.get("default")
        if value == default or (row["id"].startswith("env.") and default is None and value == ""):
            continue
        canonical[option_id] = value
    for option_id in canonical:
        for conflict in rows[option_id].get("conflicts", ()):
            other = conflict["with"]
            if other in canonical and option_id < other and not _conflict_lifted(option_id, other, canonical):
                problems.append(f"{option_id} with {other}: {conflict['why']}")
    _check_cadences(canonical, rows, problems)
    start = _canonical_start(doc.get("start"), problems)
    if any(k.startswith("ml.") for k in canonical):
        from . import ml
        try:
            ml.check_options(ml.settings(canonical))
        except ValueError as error:
            problems.append(str(error))
    note = doc.get("note") or ""
    if not isinstance(note, str):
        problems.append("note must be a string")
        note = ""
    return Recipe(options=canonical, start=start, note=note, problems=tuple(problems))


def _conflict_lifted(a: str, b: str, options: Mapping[str, Any]) -> bool:
    """A conflict with forecast.numerics binds only at strict; the cadence pairs are checked by value below."""
    pair = {a, b}
    if "forecast.numerics" in pair:
        return options.get("forecast.numerics") != "strict"
    return pair & {"forecast.radiation_seconds", "forecast.pbl_cadence"} != set()


def _check_cadences(options: Mapping[str, Any], rows: Mapping[str, Mapping[str, Any]], problems: list[str]) -> None:
    dt = options.get("forecast.dt", 360)
    try:
        dt = float(dt)
    except (TypeError, ValueError):
        return
    for option_id in ("forecast.radiation_seconds", "forecast.pbl_cadence"):
        value = options.get(option_id)
        if value is None or value == "auto":
            continue
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            problems.append(f"{option_id}={value!r}: seconds or 'auto'")
            continue
        if seconds % dt:
            problems.append(f"{option_id}={value!r}: not a whole number of {dt:g} s steps")


def load(source: Any, catalogue: Mapping[str, Mapping[str, Any]] | None = None, *, strict: bool = True) -> Recipe:
    """A Recipe from a path, JSON text, a dict or a Recipe; with ``strict`` a refused recipe raises RecipeError."""
    if isinstance(source, Recipe):
        doc: Any = source.to_json()
    elif isinstance(source, Mapping):
        doc = dict(source)
    elif isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("{")):
        doc = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        doc = json.loads(source)
    recipe = parse(doc, catalogue)
    if strict and recipe.problems:
        raise RecipeError(list(recipe.problems))
    return recipe


def default() -> Recipe:
    return load({"schema": SCHEMA_ID, "bench": BENCH, "options": {}})


def _validate(args: argparse.Namespace) -> int:
    recipe = load(args.recipe, strict=False)
    if recipe.problems:
        for problem in recipe.problems:
            print(f"hillclimb validate: REFUSED: {problem}")
        return 3
    if recipe.track == "ml" and recipe.options.get("ml.form") not in ("ai-start", "ai-boundary", "hybrid"):
        from . import ml
        try:
            ml.resolve(ml.settings(recipe.options), args.root)
        except (ValueError, OSError) as exc:
            print(f"hillclimb validate: REFUSED: {exc}")
            return 3
    print(f"hillclimb validate: valid {recipe.recipe_id} (track {recipe.track}, {len(recipe.options)} options off "
          "the default)")
    if args.json:
        print(json.dumps({"recipe_id": recipe.recipe_id, "apply": recipe.apply(), "canonical": recipe.canonical()},
                         indent=1))
    return 0


def _hash(args: argparse.Namespace) -> int:
    recipe = load(args.recipe, strict=False)
    if recipe.problems:
        for problem in recipe.problems:
            print(f"hillclimb hash: REFUSED: {problem}", file=sys.stderr)
        return 3
    print(recipe.recipe_id)
    print(recipe.canonical())
    return 0


def add_parsers(words: argparse._SubParsersAction) -> None:
    v = words.add_parser("validate", help="check a recipe against the catalogue (exit 3 with every refusal)")
    v.add_argument("recipe", help="recipe JSON file")
    v.add_argument("--json", action="store_true", help="also print the argv and environment it runs with")
    v.add_argument("--root", help="benchmark root containing registered models")
    v.set_defaults(handler=_validate)
    h = words.add_parser("hash", help="a recipe's canonical text and recipe_id")
    h.add_argument("recipe", help="recipe JSON file")
    h.set_defaults(handler=_hash)
