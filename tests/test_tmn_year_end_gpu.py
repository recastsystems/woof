"""Deep-soil temperature over the turn of the year (tmn_update = 1).

WRF hands tmnupdate grid%julian, 0.0 at 00Z on 1 January.  Counted from 1, the
year-end test passed at 00Z on 31 December and replaced the annual mean TYR by
the sum of the days run so far over one more than their number: a run started
at 00Z on 30 December had 144 K there, and a deep-soil temperature of 202 K a
day later where the soil is at 288 K.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from woof.core import tmn_update


@pytest.mark.parametrize("valid,day", [
    (datetime(2026, 1, 1), 0.0), (datetime(2026, 12, 31), 364.0),
    (datetime(2028, 12, 31, 12), 365.5), (datetime(2028, 3, 1), 60.0)])
def test_the_day_is_wrfs(monkeypatch, valid, day):
    seen = {}
    monkeypatch.setattr(tmn_update, "launch", lambda fields, tsk, **kw: seen.update(kw))
    tmn_update.advance({"tsk": None}, start_time=valid - timedelta(hours=6), elapsed_seconds=21600.0, dt=60.0)
    assert seen["julian"] == np.float32(day) and seen["year"] == valid.year


@pytest.mark.gpu
@pytest.mark.parametrize("start,dt", [
    (datetime(2026, 12, 30), 60.0), (datetime(2028, 12, 30), 60.0),
    (datetime(2026, 12, 28, 12), 45.0),
    # A step that does not divide the day: WRF's test passes on the year's
    # last step whatever the run covered.
    (datetime(2026, 12, 30), 70.0)])
def test_a_run_over_new_year_keeps_its_deep_soil_temperature(start, dt, monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof import numerics, wrf_exact

    if wrf_exact.ENABLED:
        pytest.skip("GPUWM_WRF_EXACT=1 keeps WRF's year-end test")
    monkeypatch.setattr(numerics, "_mode", "fast")
    soil = cp.asarray(np.linspace(262.0, 300.0, 64, dtype=np.float32).reshape(8, 8))
    fields = {"tmn": soil.copy(), "tsk": soil.copy()}
    tmn_update.initialize(fields, 150)
    for step in range(int(4 * 86400 / dt)):
        tmn_update.advance(fields, start_time=start, elapsed_seconds=step * dt, dt=dt)
    # The skin has been at the soil's own temperature throughout, so every
    # mean of it is that temperature.
    for name in ("tmn", "tyr"):
        assert float(cp.abs(fields[name] - soil).max()) < 0.01, name
