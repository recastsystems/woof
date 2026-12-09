"""[devices] shares: an uneven cut of the one split axis (experimental, opt-in)."""
import pytest

from woof.core.devices import DeviceOptions
from tilestream import spec as tile_spec
from tilestream.multigpu import plan_split


def test_absent_shares_keep_the_even_cut_byte_for_byte():
    even = plan_split(1505, 1135, 19, gx=2, gy=1, periodic=False)
    assert [(s.i0, s.i1, s.ci0, s.cnx) for s in even] == [(0, 752, 0, 771), (752, 1505, 733, 772)]
    assert DeviceOptions(count=2).to_mapping() == {"count": 2}
    assert "shares" not in DeviceOptions(count=2).to_json()


@pytest.mark.parametrize("gx,gy", [(2, 1), (1, 2), (3, 1)])
def test_shares_partition_the_split_axis_exactly(gx, gy):
    shares = [2.0, 3.0, 5.0][: max(gx, gy)]
    specs = plan_split(1505, 1135, 19, gx=gx, gy=gy, periodic=False, shares=shares)
    tile_spec.validate_plan(specs, 1135, 1505)
    extent = 1505 if gx > 1 else 1135
    widths = [(s.i1 - s.i0) if gx > 1 else (s.j1 - s.j0) for s in specs]
    assert sum(widths) == extent
    total = sum(shares)
    for width, share in zip(widths, shares):
        assert abs(width - extent * share / total) <= 1


def test_shares_move_columns_off_the_first_card():
    specs = plan_split(1505, 1135, 19, gx=2, gy=1, periodic=False, shares=[0.4, 0.6])
    assert (specs[0].i0, specs[0].i1, specs[1].i1) == (0, 602, 1505)
    assert specs[0].cnx == 602 + 19 and specs[1].cnx == 903 + 19


def test_options_validate_and_round_trip():
    options = DeviceOptions.from_mapping({"count": 2, "ids": [0, 1], "shares": [2, 3]})
    assert options.shares == (2.0, 3.0)
    assert options.to_mapping()["shares"] == [2.0, 3.0]
    assert options.to_json()["shares"] == [2.0, 3.0]
    assert options.resolved_grid(1505, 1135) == (1, 2)


@pytest.mark.parametrize("table", [
    {"count": 2, "shares": [1.0]},
    {"count": 2, "shares": [1.0, 0.0]},
    {"count": 2, "shares": [1.0, -2.0]},
    {"count": 2, "shares": [True, 1.0]},
    {"count": 2, "shares": "1,1"},
    {"count": 4, "grid": "2x2", "shares": [1, 1, 1, 1]},
    {"count": 1, "shares": [1.0, 1.0]},
])
def test_bad_shares_are_refused(table):
    with pytest.raises(ValueError):
        DeviceOptions.from_mapping(table)


def test_shares_never_choose_a_two_dimensional_grid():
    options = DeviceOptions(count=4, shares=(1.0, 1.0, 1.0, 1.0))
    gy, gx = options.resolved_grid(1000, 1000)
    assert min(gy, gx) == 1
