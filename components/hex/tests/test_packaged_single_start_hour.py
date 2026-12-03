"""A packaged source's intermediate admits one start hour at a lead (a lagged blend's inside half), and still refuses
a series that does not start at 0 or has a gap (a boundary interval with no file)."""
import pytest

from woof.hex.hrrr_intermediate import IntermediateRefusal
from woof.hex.packaged_intermediate import build_packaged_intermediates

HOURS_RULE = "writes the cycle's hours from 0"


def _call(tmp_path, hours):
    return build_packaged_intermediates(source="no-such-row", grib_dir=tmp_path, cycle=None, hours=hours,
                                        target=None, out_dir=tmp_path / "met", workers=1, log=lambda *_: None)


@pytest.mark.parametrize("hours", [(3, 4), (0, 2), (2, 1)])
def test_a_series_not_from_zero_or_with_a_gap_is_refused(tmp_path, hours):
    with pytest.raises(IntermediateRefusal, match=HOURS_RULE):
        _call(tmp_path, hours)


@pytest.mark.parametrize("hours", [(6,), (12,), (0,)])
def test_one_start_hour_passes_the_hours_rule(tmp_path, hours):
    with pytest.raises(Exception) as caught:          # it stops later, at the unknown row, not at the hours rule
        _call(tmp_path, hours)
    assert HOURS_RULE not in str(caught.value)
