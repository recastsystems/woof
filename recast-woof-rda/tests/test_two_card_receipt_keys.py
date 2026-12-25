# SPDX-License-Identifier: Apache-2.0
"""THE BREAKAGE THIS PREVENTS (13 July 2026 case, two cards): the 4D-Var on several cards went through, wrote its
analysis and then stopped with KeyError 'init_source', a name the routing never held, so no receipt was written and the
run counted as failed."""
import ast
from pathlib import Path

import woof_rda.engines.fourdvar as fourdvar

HERE = Path(fourdvar.__file__).parent


def _tree(name):
    return ast.parse((HERE / name).read_text(encoding="utf-8"))


def test_every_name_read_from_the_routing_is_one_it_holds():
    route = next(n for n in ast.walk(_tree("runner.py")) if isinstance(n, ast.FunctionDef) and n.name == "resolve_init_routing")
    held = {k.value for r in ast.walk(route) if isinstance(r, ast.Return) and isinstance(r.value, ast.Dict) for k in r.value.keys}
    read = {(name, n.slice.value) for name in ("runner.py", "distributed_4dvar.py") for n in ast.walk(_tree(name))
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "routing"
            and isinstance(n.slice, ast.Constant)}
    assert ("distributed_4dvar.py", "background") in read and len(held) > 10
    assert not {(name, key) for name, key in read if key not in held}
