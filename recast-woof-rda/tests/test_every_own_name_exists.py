"""A name an engine reads of itself is set somewhere in the package. WOOF_RDA_GRADIENT_GUARD=ends and =columns stopped at the
first backward run on a shape of snow and graupel that this package never makes."""
import ast
import collections
from pathlib import Path

import woof
import woof_rda

ROOT = Path(woof_rda.__file__).resolve().parent


def test_every_name_read_of_self_is_set_somewhere():
    have, read = set(), collections.defaultdict(list)
    for path in [*ROOT.rglob("*.py"), *Path(woof.__file__).resolve().parent.rglob("*.py")]:
        own = ROOT in path.parents          # the engines are read for the names their classes set, and not judged here
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                have.add(node.name)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                have.add(node.attr)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" and own:
                read[node.attr].append(f"{path.relative_to(ROOT)}:{node.lineno}")
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                have.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isidentifier():
                have.add(node.value)
            elif isinstance(node, (ast.arg, ast.keyword)) and node.arg:
                have.add(node.arg)
    assert {name: where for name, where in read.items() if name not in have} == {}
