# SPDX-License-Identifier: Apache-2.0
"""What each physics suite is, in plain words, and the nearest suite for a name nobody carries.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): ``woof hex physics list`` was 1,049 lines of JSON in which the default
suite, ``mesoscale_reference`` and ``hrrrv5`` had no description, while ``rrfs_v2_dev``, a stand-in with other cloud
physics, was described as RRFS v2; and ``--physics-suite hrrr`` was refused with the advice to add a row to a JSON file.

The rows are ``data/profiles/physics-guide.v1.json``. Every suite a forecast can name has one (tests/test_physics_guide).
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
import json
from typing import Any, Mapping

SCHEMA = "gpuwm-hex.physics-guide/v1"
TABLE_PATH = "data/profiles/physics-guide.v1.json"


@lru_cache(maxsize=1)
def rows() -> tuple[Mapping[str, Any], ...]:
    table = json.loads(resources.files("woof.hex").joinpath(TABLE_PATH).read_text(encoding="utf-8"))
    if table.get("schema") != SCHEMA:
        raise ValueError(f"{TABLE_PATH}: schema {table.get('schema')!r} is not {SCHEMA}")
    return tuple(table["suites"])


def row(name: str | None) -> Mapping[str, Any] | None:
    return next((item for item in rows() if item["name"] == name), None)


def _plain(text: str) -> str:
    return "".join(character for character in str(text).casefold() if character.isalnum())


def nearest(name: Any) -> str | None:
    """The suite somebody who typed ``name`` most likely means, or None."""
    import difflib

    asked = _plain(name)
    if not asked:
        return None
    known = {_plain(word): item["name"] for item in reversed(rows()) for word in (item["name"], *item["also"])}
    if asked in known:
        return known[asked]
    close = difflib.get_close_matches(asked, list(known), n=1, cutoff=0.6)
    return known[close[0]] if close else None


def unknown_suite(name: Any) -> str:
    """The sentence for a suite name nobody carries, or for a suite the door that was asked does not run.

    THE BREAKAGE THIS PREVENTS (0.7.15 freeze recordings): ``woof hex global --physics-suite
    rrfs_convection_permitting``, a suite of NOAA's fork that the global door does not run, was told "there is no
    physics suite called 'rrfs_convection_permitting'. Did you mean rrfs_convection_permitting ...?"."""
    guess = nearest(name)
    item = row(guess)
    main = ", ".join(entry["name"] for entry in rows()[:5])
    if item is not None and guess == str(name):
        return (f"{name} ({item['describes'].split(':')[0]}) is not a suite this command runs; it is for "
                f"{item['for']}. The main ones are {main}; `woof hex physics list` describes them all")
    hint = f"Did you mean {guess} ({item['describes'].split(':')[0]})? " if item else ""
    return (f"there is no physics suite called {str(name)!r}. {hint}The main ones are {main}; "
            "`woof hex physics list` describes them all")


def stand_in_note(name: str | None) -> str | None:
    """One line for a run that names a suite another has replaced, or None."""
    item = row(name)
    if item is None or not item.get("use_instead"):
        return None
    return (f"{name} is {item['model']}: {item['describes'][0].lower()}{item['describes'][1:]}. "
            f"--physics-suite {item['use_instead']} runs NOAA's own")


def table_text(suites: list[Mapping[str, Any]], *, width: int = 100) -> str:
    """``physics list`` as a person reads it: one short block a suite, the main ones first."""
    import textwrap

    by_name = {item["name"]: item for item in suites}
    order = [item["name"] for item in rows() if item["name"] in by_name]
    order += [name for name in by_name if name not in order]
    out = ["Physics suites. Name one with --physics-suite NAME on forecast, regional, country, global or mesh-plan.", ""]
    for name in order:
        item, state = row(name) or {}, by_name[name]
        head = name
        if item.get("default"):
            head += f"   [default: {item['default']}]"
        if item.get("experimental"):
            head += "   [experimental]"
        if item.get("use_instead"):
            head += f"   [use {item['use_instead']} instead]"
        out.append(head)
        text = item.get("describes") or state.get("describes") or "no description"
        out += textwrap.wrap(text + ".", width=width, initial_indent="    ", subsequent_indent="    ")
        if item:
            out += textwrap.wrap(f"For {item['for']}. Spacing: {item['spacing']}. From: {item['model']}.", width=width,
                                 initial_indent="    ", subsequent_indent="    ")
        if not state.get("runs", True):
            out += textwrap.wrap("Does not run here: " + "; ".join(state.get("refusals") or ()), width=width,
                                 initial_indent="    ", subsequent_indent="    ")
    out += ["", "`woof hex physics resolve --physics-suite NAME` prints the schemes a run would use; `physics list "
            "--json`", "prints every suite, scheme and refusal for a program to read."]
    return "\n".join(out)


__all__ = ["nearest", "row", "rows", "stand_in_note", "table_text", "unknown_suite"]
