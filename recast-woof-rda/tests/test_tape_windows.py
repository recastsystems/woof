"""Tape windows (tuned_compiled_model.plan_tape_windows): the planned windows cover every operation once, in order, and
each stays within its target unless one operation alone is larger; at most TAPE_WINDOWS_MAX windows."""
import pytest

T = pytest.importorskip("woof_rda.engines.fourdvar.tuned_compiled_model")


def _check(op_bytes, target):
    w = T.plan_tape_windows(op_bytes, target)
    assert w[0][0] == 0 and w[-1][1] >= len(op_bytes)
    for (a, b), (c, _) in zip(w, w[1:]):
        assert b == c and a < b
    assert len(w) <= T.TAPE_WINDOWS_MAX
    return w


def test_a_tape_that_fits_is_one_window():
    assert _check([1, 2, 3], 6) == [(0, T._ALL_OPS)]


def test_windows_stay_within_the_target():
    ops = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
    w = _check(ops, 10)
    for a, b in w:
        part = ops[a:min(b, len(ops))]
        assert sum(part) <= 10 or len(part) == 1


def test_no_more_than_the_most_windows():
    w = _check([10] * 100, 1)
    assert len(w) <= T.TAPE_WINDOWS_MAX


def test_windows_are_packed_from_the_end_when_asked(monkeypatch):
    # every run but the last stops where its window ends: a full last window leaves the least to rerun
    monkeypatch.setenv("WOOF_RDA_TAPE_WINDOWS_EVEN", "0")
    w = _check([1] * 90, 40)
    assert [min(b, 90) - a for a, b in w] == [10, 40, 40]


def test_windows_are_even_by_default(monkeypatch):
    # packed from the end, the last window kept no room to spare: on a 96 GB card at --max-vram-gib 27.8 snapshots
    # went to host memory and the plan grew from 2 windows to 4
    monkeypatch.delenv("WOOF_RDA_TAPE_WINDOWS_EVEN", raising=False)
    w = _check([1] * 90, 40)
    assert len(w) == 3
    assert [min(b, 90) - a for a, b in w] == [30, 30, 30]


def test_as_few_windows_as_the_target_allows(monkeypatch):
    ops = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
    monkeypatch.setenv("WOOF_RDA_TAPE_WINDOWS_EVEN", "0")
    assert len(_check(ops, 15)) == len(T._greedy_tape_windows(ops, 15))
    monkeypatch.delenv("WOOF_RDA_TAPE_WINDOWS_EVEN")
    assert len(_check(ops, 15)) == len(T._greedy_tape_windows(ops, 15))
    assert T.tape_window_bytes_max(ops, _check(ops, 15)) <= T.tape_window_bytes_max(ops, T._greedy_tape_windows(ops, 15))
