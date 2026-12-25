"""A run's first file holds the same variables as every later one (20 Dec 2026).

A 3 km HRRR-recipe run wrote 205 variables into its first file and 208 into
the others: SWDDIR, SWDDIF and SWDDNI joined the history only after the first
radiation call, so ``ncrcat`` stopped and ``xarray.open_mfdataset`` filled the
three with missing values.
"""
import numpy as np
import pytest

ROWS = ("SWDDIR", "SWDDIF", "SWDDNI")


@pytest.mark.parametrize("longwave,shortwave,split", [
    (4, 4, True), (5, 5, True), (3, 3, True), (7, 7, True), (1, 1, False), (0, 0, False)])
def test_the_first_file_has_the_rows_radiation_will_fill(monkeypatch, longwave, shortwave, split):
    from woof.io.history_layout import physics_history_fields
    from test_restart import _cfg, _shim_driver_state

    # The Dudhia pair writes no split and stays without the rows in every file.
    ids = dict(ra_lw_physics=longwave, ra_sw_physics=shortwave) if shortwave else {}
    cfg = _cfg(moist=True, mp_physics=10, bl_pbl_physics=1, bldt=0.0, **ids)
    state, driver = _shim_driver_state(cfg, monkeypatch)
    for name in ("tsk", "t2", "th2", "q2", "u10", "v10", "ust", "hfx", "qfx", "lh", "pblh", "grdflx",
                 "psim", "psih", "swdown", "glw"):
        driver.fields.setdefault(name, np.zeros(state.mup.shape, np.float32))
    first = physics_history_fields(driver)
    assert tuple(name in first for name in ROWS) == (split,) * 3
    if split:
        assert all(not np.asarray(first[name]).any() for name in ROWS)
        assert all(first[name].dtype == np.float32 for name in ROWS)

    # After a radiation call the producer's own flag decides, as before.
    driver.call_counts["radiation"] = 1
    driver._swdd_from_scheme = split
    later = physics_history_fields(driver)
    assert set(first) == set(later)
