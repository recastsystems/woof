"""A branch jump must not become a failed comparison against a fictitious reference."""
import importlib.util
from pathlib import Path

import pytest


def load_scorer():
    from woof.hex.torch_bridge.training import centered_check
    return centered_check.check


check = load_scorer()


def test_independent_pair_selection():
    pairs = [
        {"h": 3, "plus": 11, "minus": -7},
        {"h": 1, "plus": 5, "minus": -1},
        {"h": 0.1, "plus": 2.51, "minus": 1.49},
    ]
    good = check(2, pairs, "coefficient", 3)
    wrong = check(2, pairs, "coefficient", -3)
    assert good["selected"] == wrong["selected"] == [3, 1]
    assert good["size_pass"] and not wrong["sign_pass"]


def test_matching_centered_slopes_can_hide_a_jump():
    pairs = [{"h": h, "plus": 10 + 2*h, "minus": 10 - 2*h} for h in (1, 0.1)]
    assert check(0, pairs, "coefficient", 2)["size_pass"] is None
    station = check(0, pairs, "station", 2)
    assert station["sign_pass"] and not any(s["balanced"] for s in station["slopes"])


def test_ambiguous_full_sign_stays_unresolved():
    pairs = [{"h": 1, "plus": 1, "minus": -1}, {"h": 0.5, "plus": -1, "minus": 1}]
    r = check(0, pairs, "station", -2)
    assert r["selected"] is None and r["sign_pass"] is None


def test_station_magnitude_checks_both_amplitudes():
    pairs = [{"h": 1, "plus": 1, "minus": -1}, {"h": 0.5, "plus": 0.46, "minus": -0.46}]
    assert not check(0, pairs, "station", 1.02)["size_pass"]
    with pytest.raises(ValueError):
        check(0, [pairs[0], pairs[0]], "station")
