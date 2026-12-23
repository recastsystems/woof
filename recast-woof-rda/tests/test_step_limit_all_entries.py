"""The cap of the gradient's limiter reads all active entries of a block, on one card and on several. Runs without a card."""
import numpy as np
import pytest

pytest.importorskip("cupy")

from test_fourdvar import _make_numpy_cupy_shim  # noqa: E402
from woof_rda.engines.fourdvar import step_limits as L  # noqa: E402

N = 2_000_000


@pytest.fixture()
def wrap(monkeypatch):
    fake, wrap = _make_numpy_cupy_shim()
    monkeypatch.setattr(L, "cp", fake)
    return wrap


def gradient():
    r = np.random.default_rng(3)
    g = np.zeros(N, np.float32)
    on = r.random(N) < 0.4
    g[on] = r.standard_t(2.5, on.sum()).astype(np.float32)
    return g


def test_an_entry_at_the_threshold_of_active_does_not_move_the_cap(wrap):
    g = gradient()
    limit = np.float32(1e-5) * np.abs(g).max()
    sizes = []
    for share in (0.99, 1.01):                       # just under and just over the threshold, at the first place
        h = g.copy()
        h[0] = share * limit
        c = np.asarray(L.clip_gradient(wrap(h), L.StepLayout([(0, N)], (1.0,))))
        sizes.append(float(np.sqrt((c[1:].astype("f8") ** 2).sum())))
    assert sizes[0] == pytest.approx(sizes[1], rel=2e-6)      # every 16th entry: 5e-4 apart


def test_the_percentile_is_numpys(wrap):
    lay = L.StepLayout([(0, N)], (1.0,))
    r = np.random.default_rng(5)
    for n in (16, 17, 999, 1000, 1001, 250_001):
        a = np.abs(r.standard_t(2.5, n)).astype(np.float32)
        for q in (99.9, 99.99):
            assert lay.percentile(wrap(a), n, q, 0) == pytest.approx(np.percentile(a.astype("f8"), q), rel=1e-12)


class _Ranks:
    """Two ranks one after the other: the first pass collects what each sends, the second hands out all of it."""

    def __init__(self):
        self.sent, self.rank = {}, 0

    def allgather_1d_f32(self, a):
        self.sent[self.rank] = np.asarray(a, dtype=np.float32).copy()
        return np.concatenate([self.sent[k] for k in sorted(self.sent)])


def test_two_ranks_read_the_percentile_of_one(wrap):
    r = np.random.default_rng(7)
    a = np.abs(r.standard_t(2.5, 400_000)).astype(np.float32)
    one = L.StepLayout([(0, N)], (1.0,)).percentile(wrap(a), a.size, 99.9, 0)
    comm = _Ranks()
    lay = L.StepLayout([(0, N)], (1.0,), comm=comm)
    for comm.rank, part in ((0, a[:150_001]), (1, a[150_001:])):
        two = lay.percentile(wrap(part), a.size, 99.9, 0)
    assert two == one and max(v.size for v in comm.sent.values()) <= 401      # the largest entries only
