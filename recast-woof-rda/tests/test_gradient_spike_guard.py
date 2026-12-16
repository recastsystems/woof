"""A reverse sweep that blows up at a few points must not stop the minimiser (WOOF-RDA 1.2.5). Runs without a card."""
import numpy as np
import pytest

pytest.importorskip("cupy")

from test_fourdvar import _make_numpy_cupy_shim  # noqa: E402
from woof_rda.engines.fourdvar import step_limits as L  # noqa: E402

N = 2_000_000     # a spike is seen while it covers under 0.01 % of a block's non-zero entries: 40 of 600,000 here


@pytest.fixture()
def wrap(monkeypatch):
    fake, wrap = _make_numpy_cupy_shim()
    fake.argsort = lambda a: wrap(np.argsort(np.asarray(a)))
    fake.clip = lambda a, lo, hi: wrap(np.clip(np.asarray(a), lo, hi))
    monkeypatch.setattr(L, "cp", fake)
    return wrap


def gradient(seed=0):
    r = np.random.default_rng(seed)
    g = np.zeros((2, N), np.float32)
    for k, scale in enumerate((1.0, 30.0)):
        on = r.random(N) < 0.3
        g[k, on] = (scale * r.standard_t(2.5, on.sum())).astype(np.float32)
    return g.ravel()


def layout():
    return L.StepLayout([(0, N), (N, 2 * N)], (1.0, 0.8))


def scales(wrap, g, lay):
    p = np.asarray(L.block_preconditioner(L.clip_gradient(wrap(g), lay), lay))
    return float(p[1]), float(p[N + 1])


def test_a_spike_at_a_few_points_leaves_the_block_scale_and_is_recorded(wrap):
    g = gradient()
    clean = scales(wrap, g, layout())
    g[N + 5000:N + 5040] = 1.6e7 * np.random.default_rng(1).standard_normal(40)
    lay = layout()
    a, b = scales(wrap, g, lay)
    assert a == clean[0]                              # the other block is not touched
    assert b == pytest.approx(clean[1], rel=0.05)     # without the guard: 5e-6 of the clean scale
    (row,) = lay.spikes
    assert row["block"] == 1 and row["sweep"] == 0 and row["largest"] > 1e7 and row["entries_limited"] >= 38


def test_a_spike_smoothed_over_many_points_is_seen_too(wrap):
    """One bad point after the background-error smoothing: 300 entries, 0.05 % of the block's non-zero ones."""
    g = gradient()
    clean = scales(wrap, g, layout())
    g[N + 5000:N + 5300] = 1.6e7 * np.exp(-np.linspace(-2.0, 2.0, 300) ** 2)
    lay = layout()
    a, b = scales(wrap, g, lay)
    assert a == clean[0]
    assert b == pytest.approx(clean[1], rel=0.25)     # with the first rule alone: 1e-5 of the clean scale
    assert len(lay.spikes) == 1 and lay.spikes[0]["entries_limited"] >= 300


def test_the_spike_itself_is_limited(wrap):
    g = gradient()
    g[N + 5000] = 1.6e7
    top = np.percentile(np.abs(g[N:][g[N:] != 0]), 99.99)
    assert np.abs(np.asarray(L.clip_gradient(wrap(g), layout()))[N:]).max() <= 3.01 * top


def test_a_normal_heavy_tailed_gradient_takes_the_old_path_bit_for_bit(wrap, monkeypatch):
    lay = layout()
    out = np.asarray(L.clip_gradient(wrap(gradient()), lay))
    assert lay.spikes == []
    monkeypatch.setattr(L, "SPIKE_RATIO", float("inf"))
    monkeypatch.setattr(L, "BROAD_SPIKE_RATIO", float("inf"))
    assert np.array_equal(out, np.asarray(L.clip_gradient(wrap(gradient()), layout())))
