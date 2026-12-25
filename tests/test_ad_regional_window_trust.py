# SPDX-License-Identifier: Apache-2.0
"""The command says how far its gradient holds, and that a gradient with values not finite is not to be used.

On a convective 3 km domain the exact derivative predicted 0.64 of the forecast's change over 5 minutes, then 271
times it over 15 and 1.6e5 times over 30 (docs/adjoint-linear-window.md), and ``woof sensitivity`` printed that
gradient without a word, with the switches that help off.  No card is used here; the card test is
tests/test_ad_regional_window_trust_gpu.py.
"""
from __future__ import annotations

import argparse
import types

import numpy as np
import pytest

from woof.ad.regional import door, trust


def _cfg(dt=15.0, km_opt=4):
    return types.SimpleNamespace(dt=dt, km_opt=km_opt)


def test_a_long_window_is_exact_unless_switches_are_named():
    """THE BREAKAGE: holding pbl_top and limiters by default past 5 minutes gave storm192 (15 minutes, single
    precision) a gradient with no finite value in it; the exact one held to 0.98 of the forecast's change."""
    assert not hasattr(door, "default_held") and not hasattr(door, "LONG_WINDOW_HELD")


def test_a_gradient_with_values_not_finite_is_named_and_not_used():
    grads = {"thp": np.ones((2, 3, 3)), "u": np.ones((2, 3, 4))}
    grads["thp"][0, 0, 0] = np.nan
    grads["u"][1, 1, 1] = np.inf
    bad = trust.not_finite(grads)
    assert bad == {"thp": 1, "u": 1}
    line = trust.not_finite_words(bad, grads)
    assert line.startswith("DO NOT USE THIS GRADIENT") and "2 of its 42 values are not finite" in line
    assert trust.not_finite({"thp": np.zeros(3)}) == {}


def test_the_command_takes_exact_and_runs_the_check_by_default():
    from woof.ad import cli
    p = argparse.ArgumentParser(prog="woof")
    cli.register_cli(p.add_subparsers(dest="command"))
    a = p.parse_args(["sensitivity", "storm32", "--steps", "60", "--measure", "thp"])
    assert a.held is None and a.check == "on"
    a = p.parse_args(["sensitivity", "storm32", "--steps", "60", "--measure", "thp", "--held", "exact",
                      "--check", "off"])
    assert a.held == "exact" and a.check == "off"


def test_the_move_is_bounded_smooth_and_zero_at_the_edges():
    rng = np.random.default_rng(0)
    shape = (4, 30, 30)
    grads = {f: rng.standard_normal(shape) for f in ("u", "v", "thp", "qv")}
    start = {"u": np.zeros(shape), "v": np.zeros(shape), "thp": np.zeros(shape), "qv": np.full(shape, 0.01)}
    move = trust.direction(grads, start, edge=5, xp=np)
    for f, size in trust.SIZE.items():
        bound = size * (0.01 if f == "qv" else 1.0)
        assert np.abs(move[f]).max() <= bound * (1 + 1e-12)
        assert not move[f][:, :5].any() and not move[f][:, :, -5:].any()
    # its predicted change is a sum of squares: never negative, so never a small difference of large terms
    assert sum(float(np.sum(grads[f] * move[f])) for f in move) > 0.0


@pytest.mark.parametrize("ratio, verdict", [(1.05, "good"), (0.7, "rough"), (271.0, "bad"), (-0.3, "bad"),
                                            (float("nan"), "bad")])
def test_the_verdict_names_what_the_forecast_did(ratio, verdict):
    rows = [{"size": 1.0, "predicted": 1.0, "ratio": ratio}, {"size": 0.1, "predicted": 0.1, "ratio": 1.0}]
    got, line = trust.ratio_words(rows)
    assert got == verdict
    if verdict == "bad":
        assert "do not use this gradient" in line.lower()
        assert trust.ratio_words(rows, "; MORE")[1].endswith("; MORE")
    assert trust.ratio_words([{"size": 1.0, "predicted": 0.0, "ratio": float("nan")}])[0] == "none"
