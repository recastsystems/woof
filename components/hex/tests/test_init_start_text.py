"""The WOOF-ArWen route reads an init's start time from ``xtime`` when the init has no ``config_start_time``.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.4 fold, 3 Dec 2026): the ``hrrrv5`` init ``woof hex regional`` builds holds
its time only in ``xtime``, and ``mynn_ruc_gsl_column`` stopped at host preparation with "init carries no
config_start_time".  CPU tier.
"""

from __future__ import annotations

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex.drivers.run_cuda_v841_forecast import init_start_text


def _init(path, *, attribute=None, xtime=None):
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("StrLen", 64)
        if attribute is not None:
            ds.setncattr("config_start_time", attribute)
        if xtime is not None:
            var = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            var[0, :] = netCDF4.stringtochar(np.array([xtime.ljust(64)], "S64"))[0]
    return netCDF4.Dataset(str(path), "r")


def test_the_attribute_wins(tmp_path):
    with _init(tmp_path / "a.nc", attribute="2026-12-03_06:00:00", xtime="2026-12-03_07:00:00") as ds:
        assert init_start_text(ds) == "2026-12-03_06:00:00"


def test_xtime_when_the_attribute_is_absent(tmp_path):
    with _init(tmp_path / "b.nc", xtime="2026-12-03_06:00:00") as ds:
        assert init_start_text(ds) == "2026-12-03_06:00:00"


def test_neither_gives_empty(tmp_path):
    with _init(tmp_path / "c.nc") as ds:
        assert init_start_text(ds) == ""
