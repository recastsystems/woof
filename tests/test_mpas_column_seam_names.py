"""Both column seams' constructors read only names they bind (guard 3, 1 Dec 2026).

What it prevents: 21d7a143fe put ``self._thompson_inner_seconds = float(thompson_inner_seconds ...)`` into
``MpasColumnSuitePhysics.__init__``, which takes no such argument, so every anchored column suite (rrfs_v2_dev,
rrfs_v2_tempo_candidate: hex's ``run_mpas_column_suite``) stopped at construction with a NameError; and
``MpasColumnPhysics`` (whose phase 2 reads the attribute for Thompson, mp 8 / 28) never set it.  Read from the
source, so it runs on any CPU.
"""
from __future__ import annotations

import ast
import builtins
from pathlib import Path

import woof

SOURCE = Path(woof.__file__).resolve().parent / "core" / "mpas_column_suite.py"


def _module_and_classes():
    tree = ast.parse(SOURCE.read_text())
    module_names = set(dir(builtins))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            module_names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                module_names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.If, ast.Try)):
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Import, ast.ImportFrom)):
                    module_names.update((a.asname or a.name).split(".")[0] for a in sub.names)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    module_names.add(sub.id)
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    return module_names, classes


def _init(cls: ast.ClassDef) -> ast.FunctionDef:
    return next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "__init__")


def _unbound_loads(func: ast.FunctionDef, module_names: set[str]) -> list[tuple[str, int]]:
    bound = set(module_names)
    for node in ast.walk(func):
        if isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return sorted({(n.id, n.lineno) for n in ast.walk(func)
                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound})


def test_column_seam_constructors_read_only_bound_names():
    module_names, classes = _module_and_classes()
    for name in ("MpasColumnSuitePhysics", "MpasColumnPhysics"):
        assert _unbound_loads(_init(classes[name]), module_names) == [], name


def test_generic_seam_sets_the_thompson_inner_step_it_reads():
    _, classes = _module_and_classes()
    cls = classes["MpasColumnPhysics"]
    stores = [n for n in ast.walk(_init(cls)) if isinstance(n, ast.Attribute) and n.attr == "_thompson_inner_seconds"
              and isinstance(n.ctx, ast.Store)]
    reads = [n for n in ast.walk(cls) if isinstance(n, ast.Attribute) and n.attr == "_thompson_inner_seconds"
             and isinstance(n.ctx, ast.Load)]
    assert reads and stores, "MpasColumnPhysics reads _thompson_inner_seconds; its __init__ must set it"
