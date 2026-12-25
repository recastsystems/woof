"""A YSU drag run on a start with no orographic statistics (hrrrv5's own starts) reads the static's ten."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import ysu_gwd_start as ysu

netCDF4 = pytest.importorskip("netCDF4")


def _file(path: Path, var2d, landmask=(1, 0, 1)) -> Path:
    with netCDF4.Dataset(str(path), "w") as data:
        data.createDimension("nCells", len(var2d))
        for name in ysu.FIELDS:
            data.createVariable(name, "f4", ("nCells",))[:] = np.asarray(var2d, np.float32) * (name == "var2d")
        data.createVariable("landmask", "i4", ("nCells",))[:] = np.asarray(landmask, np.int32)
    return path


def _replace(calls):
    def run(argv, **_):
        calls.append(argv)
        Path(argv[4]).write_bytes(b"start with the static's statistics")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    return run


def test_a_start_with_no_statistics_reads_the_statics_ten(tmp_path):
    # hrrrv5's start holds var2d = 0 everywhere (its static leaves the GWD stage off, as NOAA's does): YSU's drag ran
    # on zeros, that is not at all.  The pools now read the start with the run's static's ten in their place.
    init, static = _file(tmp_path / "init.nc", (0, 0, 0)), _file(tmp_path / "static.nc", (0.35, 0, 39.2))
    calls = []
    out = ysu.statistics_start(init, static, tmp_path / "scratch", run=_replace(calls), builder="rw_mpas_static")
    assert out == (tmp_path / "scratch" / ysu.FILE_NAME).resolve() and out.read_bytes().startswith(b"start")
    assert calls[0][:4] == ["rw_mpas_static", "gwd-replace", str(init.resolve()), str(static.resolve())]


def test_a_start_that_carries_them_is_read_as_it_is(tmp_path):
    init = _file(tmp_path / "init.nc", (0.35, 0, 39.2))
    assert ysu.statistics_start(init, None, tmp_path, run=_replace(calls := []), builder="x") is None and calls == []


def test_with_no_statistics_anywhere_over_land_the_run_stops_with_mpass_words(tmp_path):
    init = _file(tmp_path / "init.nc", (0, 0, 0))
    with pytest.raises(ValueError, match="appear to be zero everywhere in the model input.*--static"):
        ysu.statistics_start(init, None, tmp_path, run=_replace([]), builder="x")
    with pytest.raises(ValueError, match="holds none either"):
        ysu.needs_statistics(init, _file(tmp_path / "static.nc", (0, 0, 0)))
    # MPAS's all-water exception (control.F physics_compatibility_check).
    # A file that is no start is left to the pool reader, which says what is wrong with it.
    (tmp_path / "text.nc").write_text("not netCDF")
    assert ysu.needs_statistics(tmp_path / "text.nc", None) is False
    sea = _file(tmp_path / "sea.nc", (0, 0, 0), landmask=(0, 0, 0))
    assert ysu.statistics_start(sea, None, tmp_path, run=_replace(calls := []), builder="x") is None and calls == []
