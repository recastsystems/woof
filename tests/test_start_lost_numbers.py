"""A start's rain, ice and droplet numbers that the source's packing lost do not draw 100 dBZ dots.

HRRR's files hold numbers packed with a fixed step: a small one comes out as zero, or as 1e-7 per kg.  The zero was
sized from its mass; the leftover was kept, and the first map of every HRRR start drew it as drops of metres.  Over
Iowa on 21 May 2024 18 UTC 100 of the 105 columns above 60 dBZ were such cells (102 dBZ at most).
"""
import numpy as np
import pytest

from woof import correct_mode
from woof.ingest.handover_numbers import drop_lost_numbers

SHAPE = (12, 13)


def _dbz(q, n, rho):
    """Rayleigh reflectivity of exponential rain, as calc_refl10cm forms it."""
    rain, number = q * rho, n * rho
    lam = np.cbrt(np.pi * 1000.0 * number / rain)
    return 10.0 * np.log10(np.maximum(720.0e18 * number / lam**6, 1.0e-3))


def _start(mp, **overrides):
    """HRRR numbers on the first six columns, the packing's leftover (6.5e-7 per kg) on the rest."""
    from test_real_init import _analyzed_hrrr_real_init
    fields = {}
    for name, value in (("QNC", 2.0e8), ("QNR", 2.0e3), ("QNI", 2.0e4)):
        number = np.full((6, *SHAPE), value, np.float32)
        number[:, :, 6:] = 6.5e-7
        fields[name] = number
        fields[name + "_SFC"] = number[0].copy()
    result, _ = _analyzed_hrrr_real_init(
        mp, shape=SHAPE, specified=True, cloud_water=[0.0, 1e-5, 2e-5, 5e-5, 2e-4, 3e-4],
        extra_fields=fields, init_kwargs={"analyzed_number_fields": ("QNC", "QNR", "QNI")}, **overrides)
    return result


@pytest.mark.parametrize("mp", [28, 8, 900])
def test_rain_beside_a_lost_number_is_rain_and_not_a_dot(mp):
    overrides = {"mp28_aerosol_source": "synthetic"} if mp == 28 else {}
    result = _start(mp, **overrides)
    state, rho = result.state, 1.0 / np.asarray(result.total_specific_volume)
    qr, nr = np.asarray(state.qr), np.asarray(state.nr)
    wet = qr > 1.0e-7
    assert wet[:, :, :6].any() and wet[:, :, 6:].any()
    dbz = _dbz(np.where(wet, qr, 1.0e-7), np.where(wet, nr, 1.0e3), rho)
    # Before the fix: above 90 dBZ on the seven columns, and the largest value of the start.
    assert dbz[wet].max() < 60.0
    lost, kept = wet.copy(), wet.copy()
    lost[:, :, :6] = kept[:, :, 6:] = False
    # Drops of a real size (mean mass under 2 mm), and the analysed number where the analysis had one.
    size = np.cbrt(6.0 * qr[lost] / (np.pi * 1000.0 * nr[lost]))
    assert 2.0e-5 < size.min() and size.max() < 2.0e-3
    assert np.abs(nr[kept] / 2.0e3 - 1.0).max() < 1.0e-3
    qi, ni = np.asarray(state.qi), np.asarray(state.ni)
    icy = qi > 1.0e-9
    assert np.cbrt(6.0 * qi[icy] / (np.pi * 890.0 * ni[icy])).max() < 1.0e-3
    counts = result.hydrometeor_initialization["lost_numbers"]["lost_number_cells"]
    assert counts["nr"] > 0 and counts["ni"] > 0


def test_exact_mode_keeps_the_analysed_word():
    result = _start(28, mp28_aerosol_source="synthetic", **correct_mode.resolve("exact").settings)
    qr, nr = np.asarray(result.state.qr), np.asarray(result.state.nr)
    assert (nr[qr > 1.0e-7] < 1.0e-6).any()
    assert "lost_numbers" not in result.hydrometeor_initialization


def test_a_number_at_the_source_models_own_limit_is_kept():
    class State:
        pass

    from woof.core.thompson_entry import np_thompson_entry_numbers
    state = State()
    state.qr = np.full((2, 3, 4), 1.0e-4, np.float32)
    state.nr = np.full((2, 3, 4), np_thompson_entry_numbers("rain", 1.0e-4, 1.0, 1.0), np.float32) * np.float32(0.99)
    before = state.nr.copy()
    state.nr[1, 2, 3] = 1.0e-7
    assert drop_lost_numbers(28, state)["lost_number_cells"] == {"nr": 1}
    assert state.nr[1, 2, 3] == 0.0                       # the cold start sizes it from its mass
    before[1, 2, 3] = 0.0
    np.testing.assert_array_equal(state.nr, before)
    # A scheme whose start seeds nothing takes the largest drop instead of none.
    state.nr[1, 2, 3] = 1.0e-7
    drop_lost_numbers(16, state)
    assert 90.0 < state.nr[1, 2, 3] < 110.0
