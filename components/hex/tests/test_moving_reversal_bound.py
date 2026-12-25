"""How far a column's cumulative mass may turn back at a move: one bound, derived from binary64 rounding, on both paths.

THE BREAKAGE THIS PREVENTS (0.7.15's candidate): the card refused above 128 eps and the processor above 1e-9 of the
column, neither number followed from the arithmetic, and a column 40,000 times further off than rounding can bring it
passed on the processor with a printed line."""
import os
from fractions import Fraction

import numpy as np
import pytest

from woof.hex import moving_vertical
from woof.hex.moving_vertical import positive_cumulative_roundoff, reversal_allowance
from test_moving_default_process import columns, products

U = 2.0**-53


def reversal(cumulative):
    """Each column's largest step back, as a share of its larger endpoint."""
    closed = np.maximum.accumulate(np.clip(cumulative, cumulative[0], cumulative[-1]), axis=0)
    scale = np.maximum(abs(cumulative[0]), abs(cumulative[-1]))
    return abs(closed-cumulative).max(axis=0)/np.where(scale > 0, scale, 1.)


@pytest.fixture
def raw(monkeypatch):
    """The cumulative masses the remap hands to the closing step, as it computed them."""
    kept = []
    close = moving_vertical.positive_cumulative_roundoff

    def record(cumulative, **options):
        kept.append((cumulative.copy(), options))
        return close(cumulative, **options)

    monkeypatch.setattr(moving_vertical, 'positive_cumulative_roundoff', record)
    return kept


def test_the_bound_counts_the_operations():
    """One aligned donor at the ground: 2 for its sum, 12 for its two evaluations, 3 for one source interface."""
    assert reversal_allowance() == pytest.approx(17*U, rel=1e-12)
    assert reversal_allowance(4, 30.) == pytest.approx((8+15+60)*U, rel=1e-12)
    assert reversal_allowance(4, 30., absolute_height=True) == pytest.approx((24+55+60)*U, rel=1e-12)
    # A thousand donors of a very thin layer 30 km up are still a million times below a binary32 product's error.
    assert reversal_allowance(1000, 1000., absolute_height=True) < 1e-12 < 2.0**-24/1e4


def test_each_term_of_the_bound_holds_against_exact_arithmetic():
    """One donor's evaluation errs by at most 6 u of its column, and its layers meet within (3 + 2 g) u."""
    rng = np.random.default_rng(3)
    remap = columns(rng, 40, 55, 1, aligned=False)
    for value in products(rng, 55, 40).values():
        mean, slope, running = moving_vertical._source_profiles(remap, value, None, True)
        for c in range(40):
            whole = Fraction(running[-1, c])
            reach = Fraction((abs(remap.source_centres[:, c])/remap.source_dz[:, c]).max())
            for k in range(55):
                below, above, middle = remap.source_zgrid[k, c], remap.source_zgrid[k+1, c], remap.source_centres[k, c]
                for z in (above, np.nextafter(above, 0.), rng.uniform(below, above)):
                    given = [Fraction(x) for x in (running[k, c], mean[k, c], slope[k, c], z, below, middle)]
                    exact = given[0] + given[1]*(given[3]-given[4]) + given[2]/2*(
                        (given[3]-given[5])**2 - (given[4]-given[5])**2)
                    made = (running[k, c] + mean[k, c]*(z-below)
                            + .5*slope[k, c]*((z-middle)**2 - (below-middle)**2))
                    assert abs(Fraction(made)-exact) <= 6*Fraction(U)*whole
                    if z == above:
                        assert exact - Fraction(running[k+1, c]) <= (3+2*reach)*Fraction(U)*whole


def test_no_binary64_column_reaches_its_bound(raw):
    turned = 0
    for levels, donors in ((9, 2), (55, 4), (55, 25), (200, 7)):
        for aligned, extended in ((True, False), (False, False), (False, True)):
            rng = np.random.default_rng([levels, donors, aligned, extended])
            for _ in range(3):
                remap = columns(rng, 300, levels, donors, aligned=aligned)
                fields = products(rng, levels, 300)
                if extended:
                    remap.extend_below_ground(np.full((levels, 300), 300.), np.ones((levels, 300)))
                for name, value in fields.items():
                    raw.clear()
                    remap.mass_intensive(value, density=fields['air'])         # stops above the bound
                    (cumulative, options), = raw
                    assert np.array_equal(options['allowance'], remap.column_reversal_allowance())
                    back = reversal(cumulative)
                    assert (back <= options['allowance']).all(), (levels, donors, aligned, extended, name)
                    turned += int((back > 0).sum())
    assert turned > 20                                                         # rounding does turn columns back here


def test_the_processor_refuses_just_above_the_bound_and_closes_just_below_it():
    """The old processor path took anything up to 1e-9 of the column with a printed line."""
    for factor, passes in ((.9, True), (1.1, False), (1e-10/reversal_allowance(), False)):
        cumulative = np.array([[0.], [.5], [.5*(1-2*factor*reversal_allowance())], [1.]])
        if passes:
            closed, receipt = positive_cumulative_roundoff(cumulative)
            assert (np.diff(closed, axis=0) >= 0).all() and receipt['changed_interfaces'] == 1
        else:
            with pytest.raises(ValueError, match='FP64 arithmetic allowance: target column 0 turns back by'):
                positive_cumulative_roundoff(cumulative)


def test_the_refusal_names_the_column_of_the_map_from_any_thread(monkeypatch):
    from woof.hex import host_parallel
    monkeypatch.setattr(host_parallel, 'MIN_PARALLEL_ELEMENTS', 1)
    monkeypatch.setattr(host_parallel, 'threads', lambda: 4)
    cumulative = np.linspace(0., 1., 6)[:, None]*np.ones((1, 4001))
    cumulative[3, 3210] = cumulative[2, 3210] - 1e-7
    with pytest.raises(ValueError, match='target column 3210 turns back by 1e-07 of its mass'):
        positive_cumulative_roundoff(cumulative)


def test_binary32_products_are_far_over_the_bound():
    """What the engine's binary32 pass made of the remap: every operation rounded to 24 bits."""
    rng = np.random.default_rng(7)
    remap = columns(rng, 300, 55, 4, aligned=False)
    value = products(rng, 55, 300)['deck']
    single = np.float32
    depth, layer = remap.source_dz.astype(single), remap.source_dzw.astype(single)
    mean = value.astype(single)*layer[:, None]/depth
    running = np.zeros((56, 300), single)
    for level in range(55):
        running[level+1] = running[level] + value[level].astype(single)*layer[level]
    out = np.zeros((56, 300), single)
    for level in range(56):
        k, height = remap.sample_layer[level], remap.sample_height[level].astype(single)
        donor = (running[-1, remap.cols] if level == 55 else running[k, remap.cols]
                 + mean[k, remap.cols]*(height-remap.source_zgrid[k, remap.cols].astype(single)))
        np.add.at(out[level], remap.rows, remap.areas.astype(single)*donor)
    out[0] = np.minimum(out[0], out[-1])
    assert out.dtype == single and reversal(out.astype(float)).max() > 1e5*remap.column_reversal_allowance().max()
    with pytest.raises(ValueError, match='not computed in binary64'):
        positive_cumulative_roundoff(out.astype(float), absolute_height=True,
                                     allowance=remap.column_reversal_allowance())


CARD = pytest.mark.skipif(os.environ.get('HEX_TEST_CUDA') != '1', reason='requires an owned CUDA card')


@CARD
def test_the_card_decides_at_the_same_bound_as_the_processor():
    """``finish_layers`` on columns placed just below and just above the bound of each."""
    cp = pytest.importorskip('cupy')
    from woof.hex import moving_vertical_cuda as cuda
    rng = np.random.default_rng(11)
    levels, cells = 7, 640
    allowance = reversal_allowance(rng.integers(1, 40, cells), rng.uniform(0., 300., cells), absolute_height=True)
    top = 10.**rng.uniform(-12., 9., cells)
    cumulative = np.linspace(0., 1., levels+1)[:, None]*top
    over = np.arange(cells) % 2 == 1
    cumulative[4] = cumulative[3] - np.where(over, 1.01, .99)*allowance*top
    _, finish = cuda._profile_kernels()
    flags = cp.zeros(cells, cp.int32)
    layers = cp.empty((levels, cells))
    words = cp.asarray(cumulative)
    finish((5,), (128,), (words, cp.ones((levels, cells)), cp.asarray(allowance), layers, flags,
        cp.zeros(cells, cp.int64), cp.zeros(cells), cp.zeros(cells), np.int32(levels), np.int64(cells),
        np.int32(1), np.int32(1)))
    assert np.array_equal(cp.asnumpy(flags) == 2, over)
    for column in range(cells):
        one = cumulative[:, column:column+1], dict(absolute_height=True, allowance=allowance[column:column+1])
        if over[column]:
            with pytest.raises(ValueError, match='FP64 arithmetic allowance'):
                positive_cumulative_roundoff(one[0], **one[1])
        else:
            closed, _ = positive_cumulative_roundoff(one[0], **one[1])
            assert closed.tobytes() == cp.asnumpy(words[:, column:column+1]).tobytes()
