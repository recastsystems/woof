"""The same-host fast-mode gate sees the run's real shape when the MPAS rank gates hand it a bare request.

THE BREAKAGE THIS PREVENTS: mpasphys.memory_admission / launch_v842 / samehost_v842 call
samehost_forecast_v841.request_options with SimpleNamespace(grid, scratch, cells).  The gate read the suite, the init
and the boundary directory only from that request, so a regional hrrrv5 run on two cards was refused as
"suite=unspecified, domain=global, cells=599987, levels=-1, ranks=2" even with GPUWM_HEX_FAST_REGIONAL_SHAPES=1
(measured on two RTX PRO 6000 cards, 3 Dec 2026).
"""
from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex.drivers import samehost_forecast_v841 as samehost
from woof.hex import turbo_controls


class _Stop(Exception):
    pass


def _init(path, regional=True):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", 7)
        ds.createDimension("nVertLevels", 59)
        v = ds.createVariable("bdyMaskCell", "i4", ("nCells",))
        v[:] = np.array([0, 0, 0, 0, 1, 2, 7 if regional else 0]) if regional else np.zeros(7, dtype=np.int32)


@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    # the battery pins strict numerics (tests/conftest.py); the fast-mode gate only runs under fast numerics
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")   # the battery may have bound strict already


def _capture(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        raise _Stop()

    monkeypatch.setattr(turbo_controls, "require_proven_fwd_speed_shape", fake)
    return seen


def test_bare_request_takes_suite_init_and_boundary_from_the_arguments(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    init = tmp_path / "init.nc"
    _init(init)
    seen = _capture(monkeypatch)
    arguments = SimpleNamespace(samehost_devices="0,1", physics_suite="hrrrv5", init=str(init),
                                lbc_dir=str(tmp_path / "lbc"), samehost_layouts=None, samehost_part=None)
    request = SimpleNamespace(grid=tmp_path / "grid.nc", scratch=tmp_path, cells=599987)
    with pytest.raises(_Stop):
        samehost.request_options(arguments, request)
    assert seen["suite"] == "hrrrv5"
    assert seen["n_levels"] == 59
    assert seen["is_regional"] is True
    assert seen["n_cells"] == 599987
    assert seen["world_size"] == 2


def test_regional_marker_in_the_init_alone_is_enough(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    init = tmp_path / "init.nc"
    _init(init)
    seen = _capture(monkeypatch)
    arguments = SimpleNamespace(samehost_devices="0,1", native_admission_suite="hrrrv5", init=str(init),
                                samehost_layouts=None, samehost_part=None)
    request = SimpleNamespace(grid=tmp_path / "grid.nc", scratch=tmp_path, cells=12)
    with pytest.raises(_Stop):
        samehost.request_options(arguments, request)
    assert seen["suite"] == "hrrrv5" and seen["is_regional"] is True and seen["n_levels"] == 59


def test_global_init_stays_global(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    init = tmp_path / "init.nc"
    _init(init, regional=False)
    seen = _capture(monkeypatch)
    arguments = SimpleNamespace(samehost_devices="0,1", physics_suite="gfs_v17", init=str(init),
                                samehost_layouts=None, samehost_part=None)
    request = SimpleNamespace(grid=tmp_path / "grid.nc", scratch=tmp_path, cells=655362)
    with pytest.raises(_Stop):
        samehost.request_options(arguments, request)
    assert seen["is_regional"] is False and seen["suite"] == "gfs_v17"


def test_real_gate_admits_the_two_card_regional_shape(tmp_path, monkeypatch):
    # From 0.7.2 the fast-mode gate refuses only strict numerics, so the two-card regional shape the gate now reads
    # correctly goes on to its layouts with no further switch.
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    init = tmp_path / "init.nc"
    _init(init)
    arguments = SimpleNamespace(samehost_devices="0,1", physics_suite="hrrrv5", init=str(init),
                                lbc_dir=str(tmp_path / "lbc"), samehost_layouts=None, samehost_part=None)
    request = SimpleNamespace(grid=tmp_path / "grid.nc", scratch=tmp_path, cells=599987)
    monkeypatch.setattr(samehost, "built_layout_arguments", lambda *a, **k: (_ for _ in ()).throw(_Stop()))
    with pytest.raises(_Stop):
        samehost.request_options(arguments, request)
