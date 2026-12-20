"""A split nest born beside resident parents takes a cut that fits the cards (fix/3018-split-cut-fits-parents).

The defect (published 3.0.17, 18 Dec 2026): `woof run` of the 200 m Kentucky tree with
`[devices] count = 2, domains = [4]` and no `shares` ran 12Z-16Z with d01-d03 resident on card 0 and was refused
at the d04 birth, "d04 spawn on card 0 needs 80.24 GiB and only 76.55 GiB is free", while card 1 had about
94 GiB free.  The even cut asked the parents' card for an equal slab.  These tests fail before the fix
(no fit_split_cut) and pin the rule: even when it fits, else shares weighted by the memory left on each card, and
where that is still over on a card, the cut that the per-card costs say fits.
"""
from tilestream.multigpu import plan_split

from woof.core.devices import DeviceOptions, fit_split_cut

GIB = 1 << 30


def _need(cards, gib):
    return {card: int(gib * GIB) for card in cards}


def test_parents_on_rank0_move_columns_to_the_free_card():
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    fitted = fit_split_cut(options, need_bytes=_need((0, 1), 80.24),
                           free_bytes={0: int(76.55 * GIB), 1: int(94.40 * GIB)},
                           grid=options.resolved_grid(1505, 1135))
    assert fitted is not options
    assert fitted.shares == (45.0, 55.0)
    assert (fitted.count, fitted.ids, fitted.domains) == (2, (0, 1), (4,))
    specs = plan_split(1505, 1135, 10, gx=2, gy=1, periodic=False, shares=fitted.shares)
    widths = [s.interior_nx for s in specs]
    assert sum(widths) == 1505 and widths[0] < widths[1]
    assert widths[0] == round(1505 * 0.45)


def test_the_even_cut_stays_when_it_fits():
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    fitted = fit_split_cut(options, need_bytes=_need((0, 1), 70.0),
                           free_bytes={0: int(76.55 * GIB), 1: int(94.40 * GIB)},
                           grid=options.resolved_grid(1505, 1135))
    assert fitted is options and fitted.shares is None


def test_given_shares_are_the_users():
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,), shares=(0.5, 0.5))
    fitted = fit_split_cut(options, need_bytes=_need((0, 1), 80.24),
                           free_bytes={0: int(76.55 * GIB), 1: int(94.40 * GIB)},
                           grid=options.resolved_grid(1505, 1135))
    assert fitted is options


def test_four_cards_one_axis_parents_on_rank0():
    options = DeviceOptions(count=4, ids=(0, 1, 2, 3), grid="1x4", domains=(4,))
    free = {0: int(40 * GIB), 1: int(94 * GIB), 2: int(94 * GIB), 3: int(94 * GIB)}
    fitted = fit_split_cut(options, need_bytes=_need((0, 1, 2, 3), 50.0), free_bytes=free,
                           grid=options.resolved_grid(1505, 1135))
    assert fitted.shares == (12.0, 29.0, 29.0, 29.0)
    assert fitted.grid == (1, 4)


def test_a_two_dimensional_split_keeps_its_cut():
    options = DeviceOptions(count=4, ids=(0, 1, 2, 3), grid="2x2", domains=(4,))
    free = {0: int(40 * GIB), 1: int(94 * GIB), 2: int(94 * GIB), 3: int(94 * GIB)}
    fitted = fit_split_cut(options, need_bytes=_need((0, 1, 2, 3), 50.0), free_bytes=free,
                           grid=options.resolved_grid(1505, 1135))
    assert fitted is options


def test_ranks_sharing_a_card_divide_its_memory():
    options = DeviceOptions(count=3, ids=(0, 0, 1), domains=(4,))
    free = {0: int(60 * GIB), 1: int(60 * GIB)}
    fitted = fit_split_cut(options, need_bytes={0: int(70 * GIB), 1: int(35 * GIB)},
                           free_bytes=free, grid=(1, 3))
    assert fitted.shares == (25.0, 25.0, 50.0)


def test_equal_room_everywhere_keeps_the_even_cut():
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    fitted = fit_split_cut(options, need_bytes=_need((0, 1), 100.0),
                           free_bytes={0: int(94 * GIB), 1: int(94 * GIB)}, grid=(1, 2))
    assert fitted is options


def _linear(fixed, per_share):
    """A price with a fixed cost per slab and a cost per unit of share, as the halo and the columns have."""
    def price(options):
        total = sum(options.shares or (1.0,) * options.count)
        shares = options.shares or (1.0,) * options.count
        return {card: int((fixed + per_share * share / total) * GIB)
                for card, share in zip(options.device_ids(), shares)}
    return price


def test_a_cut_that_fits_is_found_where_the_weighted_one_is_still_over():
    """Parents that leave 20 of 94 GiB: the halo and context are most of that card's slab."""
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    price = _linear(12.0, 80.0)
    free = {0: 20 * GIB, 1: 94 * GIB}
    fitted = fit_split_cut(options, need_bytes=price(options), free_bytes=free, grid=(1, 2), price=price)
    weighted = fit_split_cut(options, need_bytes=price(options), free_bytes=free, grid=(1, 2))
    assert weighted.shares == (18.0, 82.0) and price(weighted)[0] > free[0]
    need = price(fitted)
    assert all(need[card] <= free[card] for card in free) and fitted.shares[0] < 18.0


def test_the_weighted_cut_stays_when_it_fits_or_when_nothing_does():
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    price = _linear(8.44, 143.6)                       # the Kentucky d04, per card
    free = {0: int(76.55 * GIB), 1: int(94.48 * GIB)}
    assert fit_split_cut(options, need_bytes=price(options), free_bytes=free, grid=(1, 2),
                         price=price).shares == (45.0, 55.0)
    short = {0: 30 * GIB, 1: 60 * GIB}                 # 160 GiB of nest cannot fit in 90
    assert fit_split_cut(options, need_bytes=price(options), free_bytes=short, grid=(1, 2),
                         price=price).shares == (33.0, 67.0)


def test_a_card_too_full_for_any_slab_keeps_the_cut_in_hand():
    from woof.core.devices import DevicesRefused

    def price(options):
        raise DevicesRefused("rank 0 interior is narrower than its halo")
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    for start in (None, (45.0, 55.0)):
        kept = fit_split_cut(options, need_bytes=_need((0, 1), 80.0), free_bytes={0: GIB, 1: 94 * GIB},
                             grid=(1, 2), start=start, price=price)
        assert kept.shares == start


def test_an_admitted_cut_is_kept_while_it_fits_and_cut_again_when_it_does_not():
    options = DeviceOptions(count=2, ids=(0, 1), domains=(4,))
    need = {0: 70 * GIB, 1: 90 * GIB}
    kept = fit_split_cut(options, need_bytes=need, free_bytes={0: 76 * GIB, 1: 94 * GIB}, grid=(1, 2),
                         start=(43.0, 57.0))
    assert kept.shares == (43.0, 57.0)
    again = fit_split_cut(options, need_bytes=need, free_bytes={0: 60 * GIB, 1: 94 * GIB}, grid=(1, 2),
                          start=(43.0, 57.0))
    assert again.shares == (39.0, 61.0)
