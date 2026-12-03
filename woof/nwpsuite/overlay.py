"""Overlay rows for the suite tables: rows a separately installed package adds to the shipped registry.

``woof/data/nwpsuite`` holds the complete public tables.  A package installed beside woof may add rows to
them (a method a shape accepts, a rate and the receipt behind it, a citation, a field of a template row) by
declaring an entry point in the ``woof.nwpsuite.overlays`` group.  The entry point loads to an overlay
document (schema ``gpuwm.nwpsuite-overlay.v1``): the parsed mapping, the path of its JSON file, or a callable
returning either.  A path named in ``WOOF_NWPSUITE_OVERLAYS`` (several joined by ``os.pathsep``) is read the
same way, for an overlay file placed by hand.

An overlay is table rows, not a code path: its rows go through the same loaders, schema, validator and planner
as the shipped rows.  With nothing installed every table reads exactly as shipped.

The document::

    {"schema": "gpuwm.nwpsuite-overlay.v1",
     "tables": {"shapes.v1.json": {"shapes": {"<shape>": {"da_methods": ["<method>"]}}}, ...},
     "templates": {"<template>": {"system": [{"id": "<row>", "da": {...}}]}}}

Merge rule: an overlay only adds.  A key the table lacks is added; a mapping is merged key by key; a list gains
the items it lacks, and a list item carrying an ``id`` merges into the shipped item with that ``id``.  An overlay
that would change a value the shipped table already holds is refused (prevents an installed package silently
re-pricing or re-shaping a public row), and so is one naming a table or template the package does not ship
(prevents rows that never load being taken for rows that do).  Overlays apply to the shipped table directory
only: a ``registry_dir`` a suite names is a complete set of tables by itself.
"""
from __future__ import annotations

from copy import deepcopy
import functools
import json
import os
from pathlib import Path

from .registry import DATA, SuiteRefusal

GROUP = "woof.nwpsuite.overlays"
ENVIRONMENT = "WOOF_NWPSUITE_OVERLAYS"
SCHEMA = "gpuwm.nwpsuite-overlay.v1"
TABLES = ("rates.v1.json", "receipts.v1.json", "references.v1.json", "regions.v1.json",
          "shapes.v1.json", "suite.v1.schema.json")
KEYS = {"schema", "about", "tables", "templates"}


def _refuse(origin, message):
    raise SuiteRefusal(f"suite overlay {origin}: {message}")


def _document(origin, value, depth=0):
    """The overlay document ``value`` names (a mapping, a JSON path, or a callable returning one)."""
    if callable(value) and depth == 0:
        try:
            value = value()
        except Exception as error:  # an installed overlay that cannot produce its rows refuses by name
            _refuse(origin, f"could not be read ({error}); prevents planning without the rows it adds")
        return _document(origin, value, depth + 1)
    if isinstance(value, (str, os.PathLike)):
        try:
            value = json.loads(Path(value).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            _refuse(origin, f"could not be read ({error}); prevents planning without the rows it adds")
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        _refuse(origin, f"is not a {SCHEMA} document")
    unknown = sorted(set(value) - KEYS)
    if unknown:
        _refuse(origin, f"unknown keys {unknown}; prevents a section that is never applied")
    tables, templates = value.get("tables", {}), value.get("templates", {})
    if not isinstance(tables, dict) or not isinstance(templates, dict):
        _refuse(origin, "tables and templates must be mappings")
    for name in tables:
        if name not in TABLES:
            _refuse(origin, f"names table {name!r}, which the suite registry does not ship")
    for name in templates:
        if not (DATA / "templates" / (str(name) + ".toml")).is_file():
            _refuse(origin, f"names template {name!r}, which the suite registry does not ship")
    return value


def _discover(paths):
    found = []
    from importlib.metadata import entry_points
    for point in sorted(entry_points(group=GROUP), key=lambda item: (item.name, item.value)):
        origin = f"entry point {point.name} ({point.value})"
        try:
            value = point.load()
        except Exception as error:  # a half-installed overlay refuses instead of planning without its rows
            _refuse(origin, f"could not be loaded ({error}); prevents planning without the rows it adds")
        found.append((origin, _document(origin, value)))
    for path in filter(None, paths.split(os.pathsep)):
        found.append((path, _document(path, path)))
    return tuple(found)


@functools.lru_cache(maxsize=None)
def _installed(paths):
    return _discover(paths)


def installed():
    """``((origin, document), ...)`` for every overlay installed, in a stable order (empty when none)."""
    return _installed(os.environ.get(ENVIRONMENT, ""))


def refresh():
    """Forget the overlays read so far (after installing one, or after changing the environment variable)."""
    _installed.cache_clear()


def _add(base, patch, origin, where):
    if isinstance(patch, dict):
        if not isinstance(base, dict):
            _refuse(origin, f"{where} is not a mapping in the shipped table")
        for key, value in patch.items():
            base[key] = _add(base[key], value, origin, f"{where}.{key}") if key in base else deepcopy(value)
        return base
    if isinstance(patch, list):
        if not isinstance(base, list):
            _refuse(origin, f"{where} is not a list in the shipped table")
        for item in patch:
            if isinstance(item, dict) and "id" in item:
                match = next((row for row in base if isinstance(row, dict) and row.get("id") == item["id"]), None)
                if match is not None:
                    _add(match, item, origin, f"{where}[{item['id']}]")
                    continue
            if item not in base:
                base.append(deepcopy(item))
        return base
    if type(base) is not type(patch) or base != patch:
        _refuse(origin, f"would change {where} from {base!r} to {patch!r}; prevents an installed package "
                        "altering a shipped row")
    return base


def _shipped(directory):
    return Path(directory).resolve() == DATA.resolve()


def apply_table(directory, name, data):
    """``data`` (table ``name`` as read from ``directory``) with every installed overlay's rows added."""
    if name not in TABLES:
        raise ValueError(f"{name} is not a suite table")
    if not _shipped(directory):
        return data
    result = data
    for origin, document in installed():
        patch = document.get("tables", {}).get(name)
        if patch:
            if result is data:
                result = deepcopy(data)
            _add(result, patch, origin, name)
    return result


def read_table(directory, name):
    """Table ``name`` of ``directory``, with the installed overlays' rows when it is the shipped directory."""
    from .registry import read_json
    return apply_table(directory, name, read_json(Path(directory) / name))


def apply_template(path, raw):
    """A suite document read from ``path``, with overlay rows added when it is a shipped template."""
    path = Path(path).resolve()
    if path.parent != (DATA / "templates").resolve():
        return raw
    result = raw
    for origin, document in installed():
        patch = document.get("templates", {}).get(path.stem)
        if patch:
            if result is raw:
                result = deepcopy(raw)
            _add(result, patch, origin, f"template {path.stem}")
    return result
