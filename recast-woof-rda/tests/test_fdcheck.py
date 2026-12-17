"""A centred difference that rounds to 0 judges nothing; a wrong derivative on judged points still fails."""
import numpy as np

from woof_rda.engines import fdcheck

H = np.float32(1e-3)


def _flat(x):
    # binary32: 1 + 1e-9 x rounds to 1 near x = 1, so its centred difference is exactly 0 though its derivative is 1e-9
    return np.float32(1.0) + np.float32(1e-9) * np.asarray(x, dtype=np.float32)


def _square(x):
    x = np.asarray(x, dtype=np.float32)
    return x * x


def test_a_direction_whose_difference_rounds_to_zero_is_not_judged():
    x = np.float32(1.0)
    assert _flat(x + H) == _flat(x - H)
    for ad in (1e-9, 0.0, 5.0):          # the right derivative, a wrong 0 and a wrong 5: none can pass or fail
        r = fdcheck.direction(ad, _flat(x + H), _flat(x - H), H, rtol=1e-3)
        assert r["judged"] is False and r["relative"] is None and r["passed"] is None


def test_a_wrong_derivative_on_a_judged_direction_fails():
    x = np.float32(1.0)
    right = fdcheck.direction(2.0, _square(x + H), _square(x - H), H, rtol=1e-3)
    wrong = fdcheck.direction(2.5, _square(x + H), _square(x - H), H, rtol=1e-3)
    assert right["judged"] and right["passed"] is True
    assert wrong["judged"] and wrong["passed"] is False


def test_points_count_the_cells_they_did_not_judge():
    x = np.linspace(0.9, 1.1, 1000, dtype=np.float32)
    flat = np.arange(1000) < 600
    up, dn = x + H, x - H
    diff = np.where(flat, _flat(up).astype(np.float64) - _flat(dn), _square(up).astype(np.float64) - _square(dn))
    den = up.astype(np.float64) - dn
    assert (diff[flat] == 0).all() and (diff[~flat] != 0).all()
    right = np.where(flat, 1e-9, 2.0 * x.astype(np.float64))
    r = fdcheck.points(right, diff, den, rtol=1e-3)
    assert (r["judged"], r["not_judged"], r["failed"]) == (400, 600, 0) and r["passed"]
    # a wrong derivative where the difference is 0 is not judged: it neither passes nor fails there
    wrong_flat = np.where(flat, 7.0, right)
    r = fdcheck.points(wrong_flat, diff, den, rtol=1e-3)
    assert (r["judged"], r["not_judged"], r["failed"]) == (400, 600, 0)
    # a wrong derivative on one judged cell fails
    wrong_one = right.copy()
    wrong_one[700] *= 1.5
    r = fdcheck.points(wrong_one, diff, den, rtol=1e-3)
    assert r["failed"] == 1 and not r["passed"] and bool(r["failed_mask"][700])


def test_a_check_that_judged_nothing_does_not_pass():
    x = np.full(50, 1.0, dtype=np.float32)
    diff = _flat(x + H).astype(np.float64) - _flat(x - H)
    r = fdcheck.points(np.full(50, 1e-9), diff, np.full(50, 2e-3), rtol=1e-3)
    assert r["judged"] == 0 and r["not_judged"] == 50 and r["max_relative"] is None and r["passed"] is False


def test_another_step_at_zero_makes_the_cell_not_judged():
    x = np.float32(1.0)
    diff = _square(x + H).astype(np.float64) - _square(x - H)
    r = fdcheck.points(np.array([2.0]), np.array([diff]), np.array([2e-3]), rtol=1e-2, also=(np.array([0.0]),))
    assert r["judged"] == 0 and r["not_judged"] == 1
