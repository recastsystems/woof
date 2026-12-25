"""A start from isobaric files has its rain and snow all the way to the ground.

GFS, GDAS, ERA5 and ICON publish no rain or snow at the ground, and real.exe takes zero there: the lowest layer of
every such start held 17 % of the rain and snow just above it (GFS, 29 Jan 2022 06 UTC, New England on 3 km), and the
valleys none at all, so the opening visibility and precipitation-type maps had holes that were gone 15 minutes later.
"""
import numpy as np
import pytest

from woof import correct_mode

#: 100, 300, 500, 700, 850 hPa and a 1000 hPa level that lies at the ground, where the source has none.
ALOFT = np.array([0.0, 2e-5, 2e-5, 2e-5, 2e-5, 0.0], np.float32)[:, None, None]


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    import woof.numerics as numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")


def _start(mp=28, numbers=False, **overrides):
    from test_real_init import _analyzed_hrrr_real_init
    fields = {name: ALOFT * scale for name, scale in (("QC", 1), ("QR", 5), ("QI", 1), ("QS", 10), ("QG", 5))}
    kwargs = {}
    if numbers:
        fields["QNR"], fields["QNR_SFC"] = ALOFT * 1.0e8, np.zeros((4, 5), np.float32)
        kwargs = {"analyzed_number_fields": ("QNR",)}
    if mp == 28:
        overrides.setdefault("mp28_aerosol_source", "synthetic")
    result, _ = _analyzed_hrrr_real_init(mp, shape=(4, 5), extra_fields=fields, init_kwargs=kwargs, **overrides)
    return result


@pytest.mark.parametrize("mp", [28, 8, 6])
def test_what_falls_reaches_the_ground(mp):
    result = _start(mp)
    state = result.state
    for name, value in (("qr", 1.0e-4), ("qs", 2.0e-4), ("qg", 1.0e-4)):
        # Before the fix the lowest layer held under a fifth of it.
        np.testing.assert_allclose(np.asarray(getattr(state, name))[:2], value, rtol=1e-5)
    # Cloud does not fall: its value at the ground stays the source's none.
    assert np.asarray(state.qc)[0].max() < 0.5 * 2.0e-5
    receipt = result.hydrometeor_initialization
    assert receipt["ground_value"]["species"] == ["QR", "QS", "QG"]


def test_the_number_goes_with_its_mass():
    state = _start(numbers=True).state
    np.testing.assert_allclose(np.asarray(state.nr)[:2], 2.0e3, rtol=1e-5)


@pytest.mark.parametrize("how", ["exact", "strict", "key"])
def test_real_exes_zero_stays_where_it_is_asked_for(how, monkeypatch):
    overrides = {}
    if how == "exact":
        overrides = correct_mode.resolve("exact").settings
    elif how == "strict":
        import woof.numerics as numerics
        monkeypatch.setattr(numerics, "mode", lambda: "strict")
    else:
        overrides = {"vinterp_ground_floor": False}
    result = _start(**overrides)
    assert 0.0 < np.asarray(result.state.qs)[0].max() < 0.5 * 2.0e-4
    assert "ground_value" not in result.hydrometeor_initialization
