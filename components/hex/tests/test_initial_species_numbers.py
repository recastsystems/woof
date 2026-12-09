"""An init with every mass of the row but not its trailing number species starts them at zero (morrison from GFS)."""
from __future__ import annotations

import pytest

from woof.hex.drivers.run_cuda_v841_forecast import select_initial_scalar_names

MORRISON = ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni", "ns", "ng")  # the order the refusal named


def test_a_gfs_start_runs_the_morrison_row_with_ns_and_ng_cold():
    gfs_start = dict.fromkeys(("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni"))
    assert select_initial_scalar_names(gfs_start, MORRISON) == MORRISON[:8]


def test_a_missing_mass_still_refuses():
    no_graupel = dict.fromkeys(("qv", "qc", "qr", "qi", "qs", "nr", "ni"))
    with pytest.raises(ValueError, match="partial model species row"):
        select_initial_scalar_names(no_graupel, MORRISON)


def test_a_number_missing_inside_the_row_still_refuses():
    gap = dict.fromkeys(("qv", "qc", "qr", "qi", "qs", "qg", "ni", "ns", "ng"))
    with pytest.raises(ValueError, match="partial model species row"):
        select_initial_scalar_names(gap, MORRISON)


def test_a_complete_row_is_kept_whole():
    assert select_initial_scalar_names(dict.fromkeys(MORRISON), MORRISON) == MORRISON
