"""What published packages import from woof is still here.

woof hex, woof global, recast-woof-ocean and recast-woof-nam accept every
woof up to the next minor (or major) version, so pip pairs their published
releases with this one.  The breakage this prevents: the 3.0.20 candidate
removed ``woof.config.RUC_OPTION_IDENTITY``, and woof global 0.5.3 stopped
at its first import beside it.

Read from the source by its syntax tree, so the check needs no card and none
of the optional packages a module imports.
"""

from __future__ import annotations

import ast
import json
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# (WOOF) the names were read from packages beside gpuwm; WOOF holds the same modules as woof
TABLE = json.loads((ROOT / "tests" / "data" / "published_companion_imports.json").read_text(encoding="utf-8").replace('"module": "gpuwm', '"module": "woof'))


def _source(module: str) -> Path | None:
    base = ROOT.joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=None)
def _names(module: str) -> tuple[frozenset[str], bool]:
    """The module's top-level names, and whether a module ``__getattr__`` answers any other."""

    tree = ast.parse(_source(module).read_text(encoding="utf-8"))
    names, lazy = set(), False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            lazy |= node.name == "__getattr__" and node in tree.body
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    return frozenset(names), lazy


@pytest.mark.parametrize("row", TABLE["imports"], ids=lambda row: f"{row['module']}:{row['name']}")
def test_a_name_a_published_package_imports_is_here(row):
    module, name = row["module"], row["name"]
    if module == "woof.tui_worker":
        pytest.skip("(WOOF) the terminal workspace is gpuwm's own; only gpuwm-global, which runs beside gpuwm, asks for it")
    assert _source(module) is not None, f"{module} is gone; {', '.join(row['packages'])} import it"
    if name in (None, "*") or _source(f"{module}.{name}") is not None:
        return
    names, lazy = _names(module)
    assert name in names or lazy, f"{module}.{name} is gone; {', '.join(row['packages'])} import it"


def test_the_table_covers_the_releases_it_was_read_from():
    packages = {package.split("-")[0] for row in TABLE["imports"] for package in row["packages"]}
    assert packages == {"gpuwm_hex", "gpuwm_global", "recast_woof_ocean", "recast_woof_nam"}
