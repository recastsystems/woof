"""A budget on a card that other programs use too: their memory is not this program's (hbm_adjoint_engine). No card needed."""
import ast
from pathlib import Path

import pytest

import woof_rda.engines.fourdvar as pkg

G = 2 ** 30


@pytest.fixture(scope="module")
def outside():
    tree = ast.parse((Path(pkg.__file__).parent / "hbm_adjoint_engine.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "outside_beside_others")
    space = {}
    exec(compile(ast.Module([fn], []), "hbm_adjoint_engine.py", "exec"), space)
    return space["outside_beside_others"]


def test_the_neighbours_memory_is_not_ours(outside):
    # 32 GiB card, neighbour 15, our context and stack 1, budget 14: 13 GiB of the budget are left, not -2
    assert outside(16 * G, 15 * G, 32 * G, 14 * G) == 1 * G


def test_alone_on_the_card_nothing_changes(outside):
    assert outside(3 * G, 0, 32 * G, 14 * G) == 3 * G == outside(3 * G, 0, 32 * G, 0)


def test_a_budget_the_neighbour_does_not_leave_is_cut(outside):
    # neighbour 25 of 32: 7 GiB are there, our own 1 outside the pool, so 6 of a budget of 14 can be used
    assert 14 * G - outside(26 * G, 25 * G, 32 * G, 14 * G) == 6 * G
