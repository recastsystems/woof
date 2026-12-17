"""The global driver's receipt names the mesh it ran on (WOOF-RDA 1.2.6). Runs without a card.

Run on the 60 km globe (163,842 cells), the receipt of 1.2.5 said "15 km, 2,621,442 cells", a fixed string.
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "woof_rda/engines/global_4dvar/native_15km_8gpu_4dvar.py"


def _receipt_mesh_value():
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    for node in ast.walk(main):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "receipt" for t in node.targets):
            d = node.value
            for k, v in zip(d.keys, d.values):
                if isinstance(k, ast.Constant) and k.value == "mesh":
                    return v
    raise AssertionError("no receipt['mesh'] in main()")


def test_the_receipt_mesh_comes_from_the_partition():
    v = _receipt_mesh_value()
    assert isinstance(v, ast.JoinedStr), "the receipt's mesh is a fixed string"
    got = eval(compile(ast.Expression(v), "<mesh>", "eval"), {}, {"part_info": {"n_global_cells": 163842}})
    assert got == "hex-x1.163842-native (163,842 cells, 0 LBCs)"
    got = eval(compile(ast.Expression(v), "<mesh>", "eval"), {}, {"part_info": {"n_global_cells": 2621442}})
    assert "2,621,442 cells" in got
