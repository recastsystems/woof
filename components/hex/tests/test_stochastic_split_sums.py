"""A member split over cards and the same member on one card take the same SKEB sums (CPU, numpy as the array module)."""
import numpy as np

from woof.hex.stochastic import owned_sums


def _split(rng, n, ranks):
    cut = np.sort(rng.choice(np.arange(1, n), ranks - 1, replace=False))
    return np.split(rng.permutation(n), cut)


def test_split_partials_round_to_the_one_card_words():
    """The ranks' float64 partials added in rank order (RankSums) round to the words one card takes."""
    rng = np.random.default_rng(804)
    levels, edges = 55, 122_880                       # the 120 km globe's levels and edges
    sink = (rng.lognormal(-9, 2, (levels, edges)) * (rng.random((levels, edges)) < .6)).astype(np.float32)
    raw = (rng.uniform(.6e5, 1.4e5, edges) * rng.uniform(.6e5, 1.4e5, edges)).astype(np.float32)
    weight = raw / np.float32(float(owned_sums(np, raw, None, edges)))
    one = owned_sums(np, sink, weight[None, :], edges).astype(np.float32)
    for ranks in (2, 3, 4):
        parts = _split(rng, edges, ranks)
        total = np.zeros(1, np.float64)
        for idx in parts:
            total = total + owned_sums(np, raw[idx], None, idx.size)
        split_weight = raw / np.float32(total[0])
        assert split_weight.tobytes() == weight.tobytes()
        summed = np.zeros(levels, np.float64)
        for idx in parts:
            summed = summed + owned_sums(np, sink[:, idx], split_weight[None, idx], idx.size)
        assert summed.astype(np.float32).tobytes() == one.tobytes()
    # The breakage: the one card's former float32 sums are not those words.
    assert np.sum(sink*weight[None, :], axis=1, dtype=np.float32).tobytes() != one.tobytes()


def test_owned_sums_count_only_the_owned_entities():
    words = np.array([[1, 2, 4, 1e9]], np.float32)
    assert owned_sums(np, words, None, 3).tolist() == [7.0]
    assert owned_sums(np, words, np.array([[2, 2, 2, 2]], np.float32), 2).tolist() == [6.0]


def test_one_card_and_split_routes_use_the_owned_sums():
    from pathlib import Path
    import woof.hex.stochastic as stochastic
    text = Path(stochastic.__file__).read_text()
    budget = text[text.index('def _partition_budget'):text.index('def receipt')]
    assert 'owned_sums(cp, sink, w[None, :], oe)' in budget and 'owned_sums(cp, thermal, area, oc)' in budget
    apply = text[text.index('    def apply(self, held'):text.index('    def _guard_fields(self')]
    assert 'owned_sums(cp, sink, r.edge_weight[None, :], ne)' in apply
    patterns = text[text.index('def _skeb_patterns'):text.index('def _kinetic_sink')]
    assert 'owned_sums(cp, thermal, r.area, nc)' in patterns
    assert 'cp.sum(area)' not in text and 'cp.sum(self.edge_weight)' not in text
