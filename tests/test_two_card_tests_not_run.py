"""A session on one card names the split tests it did not run.

The breakage: tests that need two cards skip on every home machine, and the
session still ended green with nothing said, so a release could pass with none
of them run (item 162).
"""

from types import SimpleNamespace

from conftest import two_card_tests_not_run


def _skipped(nodeid, reason):
    return SimpleNamespace(nodeid=nodeid, longrepr=("t.py", 1, f"Skipped: {reason}"))


def test_the_two_card_skips_are_named_and_no_other():
    reports = [
        _skipped("a::split", "two-device identity requires two CUDA devices; this host has one"),
        _skipped("b::peer", "two visible cards are required"),
        _skipped("c::card", "the state-card test needs two visible CUDA cards"),
        _skipped("d::slow", "needs a GPU"),
        _skipped("e::two", "two of the fields are absent"),
        _skipped("f::four", "cards (2, 3) need 4 visible CUDA cards"),
    ]
    assert two_card_tests_not_run(reports) == ["a::split", "b::peer", "c::card", "f::four"]
