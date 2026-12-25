"""A 4D-Var that has written its analysis must not end on a name it deleted before: found on a real case after 14 minutes."""
import ast
from pathlib import Path

import pytest

import woof_rda

ENGINES = sorted(p for p in (Path(woof_rda.__file__).parent / "engines").rglob("*.py"))


def read_after_delete(tree):
    """(function, name, line) of each name a function deletes in its own body, or in one branch of it, and reads further down
    without setting it again."""
    found = []

    def own(node):          # the nodes of a function without those of the functions inside it
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            yield child
            yield from own(child)

    for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        nodes = list(own(fn))
        loops = [(n.lineno, n.end_lineno) for n in nodes if isinstance(n, (ast.For, ast.While))]
        names = [n for n in nodes if isinstance(n, ast.Name)]
        for gone in (n for n in names if isinstance(n.ctx, ast.Del)):
            if any(a <= gone.lineno <= b for a, b in loops):
                continue
            sets = [n.lineno for n in names if n.id == gone.id and isinstance(n.ctx, ast.Store) and n.lineno > gone.lineno]
            for n in names:
                if n.id == gone.id and isinstance(n.ctx, ast.Load) and n.lineno > gone.lineno and not any(s <= n.lineno for s in sets):
                    found.append((fn.name, n.id, n.lineno))
    return found


def test_the_check_sees_the_fault_it_was_written_for():
    assert read_after_delete(ast.parse("def f():\n    model = 1\n    del model\n    return model\n")) == [("f", "model", 4)]


@pytest.mark.parametrize("path", ENGINES, ids=lambda p: p.stem)
def test_no_engine_reads_a_name_it_has_deleted(path):
    assert read_after_delete(ast.parse(path.read_text(encoding="utf-8"))) == []
