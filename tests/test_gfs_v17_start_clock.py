"""The gfs_v17 photochemistry start clock: one decoder of GFS's ISO start array, in every reader.

THE BREAKAGE THIS PREVENTS (3.0.9): the host's clock writes ``date_and_time_at_model_initialization_in_iso_order``
as ``[year, month, day, 0, hour, minute, second, 0]``; the binary64 binder (GfsV17Bindings.photochemistry) and the
photochemistry derivative twin built their start as ``datetime(*iso[:5])``, so a 12Z start became 00:12 and the
ozone and water-vapour forcing was interpolated 11 h 48 min early, while the binary32 pool decoded 12:00.
These tests run the binder's and the twin's own code with the device array module replaced by numpy and the
photochemistry object replaced by a recorder of the start time it is given.
"""
from __future__ import annotations

import sys
import types
from datetime import datetime

import numpy as np
import pytest

from woof.core import gfs_v17_bind as B

STARTS = ((0, 0), (6, 15), (12, 0), (18, 30))


def _iso(hh, mm):
    return np.array([2024, 5, 21, 0, hh, mm, 0, 0], dtype=np.int32)


class _Stop(Exception):
    pass


def _numpy_cupy(monkeypatch):
    """A stand-in for cupy with the few names the photochemistry slot and its twin touch before building."""
    cp = types.ModuleType("cupy")
    cp.ndarray = np.ndarray
    cp.float32, cp.float64, cp.int32 = np.float32, np.float64, np.int32
    cp.asarray = lambda a, dtype=None: np.asarray(a, dtype=dtype)
    cp.asnumpy = lambda a: np.asarray(a)
    cp.ascontiguousarray = lambda a, dtype=None: np.ascontiguousarray(a, dtype=dtype)
    cp.zeros_like = np.zeros_like
    cp.zeros = np.zeros

    class _Err(Exception):
        pass

    cuda = types.SimpleNamespace(Device=lambda *a: types.SimpleNamespace(id=0),
                                 runtime=types.SimpleNamespace(CUDARuntimeError=_Err))
    cp.cuda = cuda
    monkeypatch.setitem(sys.modules, "cupy", cp)
    return cp


def _record_start(monkeypatch, seen):
    from woof.core import gfs_photochem as G

    def recorder(*, latitude_deg, start_time, **kw):
        seen.append(start_time)
        raise _Stop

    monkeypatch.setattr(G, "GfsPhotochemistry", recorder)


def _pool(hh, mm, ncol=3, nlev=4):
    return {
        "flag_for_nrl_2015_ozone_scheme": 1, "flag_for_stratospheric_water_vapor_physics": 1,
        "flag_for_nrl_2006_ozone_scheme": 0,
        "tracer_concentration": np.zeros((10, nlev, ncol)),
        "tendency_of_tracer_concentration": np.zeros((10, nlev, ncol)),
        "tendency_of_air_temperature": np.zeros((nlev, ncol)),
        "tendency_of_x_wind": np.zeros((nlev, ncol)), "tendency_of_y_wind": np.zeros((nlev, ncol)),
        "latitude_in_degree": np.zeros(ncol),
        "date_and_time_at_model_initialization_in_iso_order": _iso(hh, mm),
    }


@pytest.mark.parametrize("hh,mm", STARTS)
def test_one_decoder_reads_hour_and_minute_from_words_4_and_5(hh, mm):
    assert B.start_time_from_iso(_iso(hh, mm)) == datetime(2024, 5, 21, hh, mm, 0)


def test_binary32_pool_uses_the_binders_decoder():
    from woof.core import gfs_v17_pool_f32 as pool
    assert pool._start_time_from_iso is B.start_time_from_iso


@pytest.mark.parametrize("hh,mm", STARTS)
def test_binary64_binder_photochemistry_starts_at_the_runs_start(monkeypatch, hh, mm):
    _numpy_cupy(monkeypatch)
    seen = []
    _record_start(monkeypatch, seen)
    binder = B.GfsV17Bindings.__new__(B.GfsV17Bindings)
    binder.ncol, binder.nlev = 3, 4
    state = types.SimpleNamespace(fields=_pool(hh, mm))
    with pytest.raises(_Stop):
        binder.photochemistry(state, None)
    assert seen == [datetime(2024, 5, 21, hh, mm, 0)]


@pytest.mark.parametrize("hh,mm", STARTS)
def test_photochemistry_twin_starts_and_keys_on_the_runs_start(monkeypatch, hh, mm):
    _numpy_cupy(monkeypatch)
    seen = []
    _record_start(monkeypatch, seen)
    from woof.ad.gfsv17_drag_photochem import slots as S
    twin_slot = next(c for c in vars(S).values()
                     if isinstance(c, type) and hasattr(c, "_get_twin"))
    obj = twin_slot.__new__(twin_slot)
    obj._twin, obj._key = None, None
    obj.slot = "GFS_photochemistry"
    with pytest.raises(_Stop):
        obj._get_twin(_pool(hh, mm))
    assert seen == [datetime(2024, 5, 21, hh, mm, 0)]


def test_binary64_and_binary32_agree_at_12z():
    from woof.core import gfs_v17_pool_f32 as pool
    iso = _iso(12, 0)
    assert B.start_time_from_iso(iso) == pool._start_time_from_iso(iso) == datetime(2024, 5, 21, 12, 0)


@pytest.mark.parametrize("host", ("gfs_v17_host.GfsV17Host", "gfs_v17_pool_f32.GfsV17HostF32"))
@pytest.mark.parametrize("start,elapsed,days", (
    (datetime(2026, 12, 8, 12), 3600.0, 365), (datetime(2024, 5, 21, 0), 0.0, 366),
    (datetime(2027, 12, 31, 18), 12 * 3600.0, 366)))
def test_the_clock_gives_the_year_its_own_length(host, start, elapsed, days):
    """THE BREAKAGE THIS PREVENTS: the pool template is of 2024, and no run set Noah-MP's year length, so every
    forecast of 2025 or 2026 read its monthly leaf area on a year of 366 days."""
    import importlib
    module, name = host.split(".")
    cls = getattr(importlib.import_module("woof.core." + module), name)
    self = types.SimpleNamespace(f={"number_of_days_in_current_year": 366 if days == 365 else 365}, kdt=0, dt=360.0,
                                 start_time=start, cp=np, _fast_fwd=False, _date_us_dev=None)
    cls._clock(self, elapsed)
    assert self.f["number_of_days_in_current_year"] == days
