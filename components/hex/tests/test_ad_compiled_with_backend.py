# SPDX-License-Identifier: Apache-2.0
"""--reverse compiled and --ad-backend livetape name two different reverses: a door asked for both refuses by name
before any card, instead of running one and dropping the other (adjoint-test dispatches the live tape first)."""
from __future__ import annotations

import argparse

import pytest

from woof.hex import ad_doors as d


def _args(door: str, *words: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args([door, "--out", "_", *words])


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_compiled_with_livetape_is_refused_by_name(door):
    args = _args(door, "--reverse", "compiled", "--dycore-only", "--ad-backend", "livetape")
    with pytest.raises(d.AdDoorError, match="two different reverses"):
        d.compiled_route(args, door)


def test_adjoint_test_refuses_the_pair_before_the_live_tape_runs(monkeypatch):
    from woof.hex.ad.livetape import door as livetape_door
    ran = []
    monkeypatch.setattr(livetape_door, "run_door", lambda args: ran.append(args) or 0)
    monkeypatch.setattr(d, "refuse_backend", lambda args, door: None)   # this host may lack the live-tape install
    args = _args("adjoint-test", "--reverse", "compiled", "--dycore-only", "--ad-backend", "livetape")
    with pytest.raises(d.AdDoorError, match="two different reverses"):
        d.run_adjoint_test(args)
    assert ran == []


def test_the_default_reverse_with_either_backend_is_not_the_compiled_route():
    assert d.compiled_route(_args("adjoint-test"), "adjoint-test") is False
    assert d.compiled_route(_args("adjoint-test", "--ad-backend", "livetape"), "adjoint-test") is False
