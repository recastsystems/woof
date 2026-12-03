# SPDX-License-Identifier: Apache-2.0
"""The opt-in gfs_v17 coupled ocean (woof.core.gfs_v17_ocean_coupler), on the CPU.

What each test prevents:
* a run without WOOF_GFS_V17_OCEAN_GRID importing or running any of the coupler (the default must not move);
* a coupled request that cannot be honoured (no woof global, no grid file, an unknown hand-over mode, a run split
  over several cards, a resume of or into a coupled run) going on as something else instead of stopping by name;
* the coupled gate stopping a run that only writes its state (the forecast exports it for every history frame);
* the remap losing flux between the MPAS columns and the tripolar ocean, or its transposes not being transposes;
* either host (binary64 and the opt-in binary32 pool) forgetting to hand the step to the coupler.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from woof.core import gfs_v17_host as host_mod

WORD = "WOOF_GFS_V17_OCEAN_GRID"


def test_default_off_imports_nothing_and_attaches_nothing(monkeypatch):
    monkeypatch.delenv(WORD, raising=False)
    code = ("import sys, types\n"
            "from woof.core import gfs_v17_host as h\n"
            "assert h._ocean_attach(types.SimpleNamespace(ncol=4, nmesh=4)) is None\n"
            "h._ocean_refuse_resume({})\n"
            "assert h._ocean_mark(types.SimpleNamespace(ocean=None), {'a': 1}) == {'a': 1}\n"
            "assert 'woof.core.gfs_v17_ocean_coupler' not in sys.modules, 'coupler imported with the word off'\n"
            "assert not any(m.startswith('arwen_global') for m in sys.modules)\n")
    env = {k: v for k, v in __import__("os").environ.items() if k != WORD}
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_a_coupled_run_writes_its_state_but_is_not_resumed(monkeypatch):
    import types
    monkeypatch.delenv(WORD, raising=False)
    assert host_mod._ocean_mark(types.SimpleNamespace(ocean=object()), {"a": 1}) == {"a": 1, "ocean_coupled": True}
    host_mod._ocean_refuse_resume({"a": 1})                       # an uncoupled checkpoint, uncoupled run: goes on
    with pytest.raises(ValueError, match="from a coupled-ocean checkpoint"):
        host_mod._ocean_refuse_resume({"ocean_coupled": True})
    monkeypatch.setenv(WORD, "/nonexistent/grid.npz")
    with pytest.raises(ValueError, match="resume with WOOF_GFS_V17_OCEAN_GRID set"):
        host_mod._ocean_refuse_resume({"a": 1})


def test_rank_slice_refused(monkeypatch):
    monkeypatch.setenv(WORD, "/nonexistent/grid.npz")
    from woof.core import gfs_v17_ocean_coupler as oc
    import types
    with pytest.raises(ValueError, match="one card's whole globe"):
        oc.attach(types.SimpleNamespace(ncol=100, nmesh=400))


def test_missing_ocean_package_refused_by_name(monkeypatch):
    from woof.core import gfs_v17_ocean_coupler as oc
    for name in [m for m in sys.modules if m == "arwen_global" or m.startswith("arwen_global.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "arwen_global", None)
    with pytest.raises(RuntimeError, match="woof global"):
        oc._ocean_modules()


def test_grid_file_and_mode_refused_by_name(monkeypatch, tmp_path):
    from woof.core import gfs_v17_ocean_coupler as oc
    import types
    host = types.SimpleNamespace(ncol=4, nmesh=4, f={}, cp=np)
    monkeypatch.setenv(WORD, str(tmp_path / "absent.npz"))
    with pytest.raises(FileNotFoundError, match="no tripolar grid file there"):
        oc.GfsV17OceanCoupler.from_env(host)
    grid = tmp_path / "grid.npz"
    grid.write_bytes(b"x")
    monkeypatch.setenv(WORD, str(grid))
    monkeypatch.setenv("WOOF_GFS_V17_OCEAN_MODE", "skin")
    with pytest.raises(ValueError, match="'nsst'"):
        oc.GfsV17OceanCoupler.from_env(host)


def test_binary32_host_hands_the_step_to_the_coupler():
    """The binary32 pool runs the binary64 host's post-microphysics (which ends with the hand-off) and attaches the
    coupler when it is built; its exported state marks a coupled run and its resume refuses one, as the binary64
    host's do."""
    import inspect
    from woof.core.gfs_v17_pool_f32 import GfsV17HostF32
    after = inspect.getsource(GfsV17HostF32.after_microphysics)
    assert "_host.GfsV17Host.after_microphysics(" in after
    assert "self.ocean = _host._ocean_attach(self)" in inspect.getsource(GfsV17HostF32.__init__)
    assert "return _host._ocean_mark(self, {" in inspect.getsource(GfsV17HostF32.export_state)
    assert "_host._ocean_refuse_resume(payload)" in inspect.getsource(GfsV17HostF32.restore_state)
    assert "return _ocean_mark(self, {" in inspect.getsource(host_mod.GfsV17Host.export_state)
    assert "_ocean_refuse_resume(payload)" in inspect.getsource(host_mod.GfsV17Host.restore_state)


def test_binary64_host_hands_the_step_to_the_coupler_once():
    """The hand-off happens once a step, from the post-microphysics."""
    import inspect
    src = inspect.getsource(host_mod.GfsV17Host.after_microphysics)
    assert src.count("after_step(") == 1


def test_binary64_host_hands_the_step_to_the_coupler():
    import inspect
    src = inspect.getsource(host_mod.GfsV17Host.after_microphysics)
    tail = src.rstrip().splitlines()[-3:]
    assert 'ocean = getattr(self, "ocean", None)' in tail[0] and "ocean.after_step(f, dt=self.dt, kdt=self.kdt)" in tail[2]
    assert "self.ocean = _ocean_attach(self)" in inspect.getsource(host_mod.GfsV17Host.__init__)


@pytest.mark.parametrize("n", [256, 4096])
def test_remap_conserves_reaches_every_water_column_and_transposes_exactly(n):
    """n=256: columns coarser than the 10 degree test ocean; n=4096: finer, the case of a 60 km mesh on a 1 degree
    ocean, where the exchange once left most water columns without the ocean and the ocean without most fluxes."""
    tri = pytest.importorskip("arwen_global.ocean_dyn.tripolar")
    from woof.core.gfs_v17_ocean_coupler import MpasTripolarRemap

    g = tri.idealized_tripolar(nx=36, ny_south=6, ny_merc=14, ny_bipolar=10, nz=6, depth_m=2000.0,
                               pole_island_deg=6.0)
    rng = np.random.default_rng(42)
    i = np.arange(n, dtype=np.float64) + 0.5    # columns spread over the sphere (Fibonacci points)
    lat = np.rad2deg(np.arcsin(1.0 - 2.0 * i / n))
    lon = np.mod(np.rad2deg(2.0 * np.pi * i / ((1.0 + np.sqrt(5.0)) / 2.0)), 360.0)
    area = np.full(n, 4.0 * np.pi * (6_371_220.0 ** 2) / n)
    water = np.ones(n, dtype=bool)
    water[: n // 12] = False                    # land columns: their coastal ocean cells fill from the nearest sea

    rm = MpasTripolarRemap(g, atm_lat_deg=lat, atm_lon_deg=lon, atm_area_m2=area, atm_water_mask=water)
    if n > 1000:
        assert rm.fill_atm_from_ocean > 0       # the regime under test is exercised
    # every water column gets the ocean, every wet cell the atmosphere
    back = rm.to_atmosphere(np.full((g.ny, g.nx), 12.345), np)
    assert np.allclose(back[water], 12.345, rtol=0, atol=1e-12)
    there, _ = rm.to_ocean(np.full(n, 7.0), np, spread=False)
    assert np.allclose(there[g.wet], 7.0, rtol=0, atol=1e-12)

    dx = rng.normal(40.0, 100.0, size=n)
    dy = rng.normal(0.0, 1.0, size=(g.ny, g.nx))
    y, _ = rm.to_ocean(dx, np, spread=True)
    tot_a = float((np.where(water, dx, 0.0) * rm.area_a).sum())    # every water column's flux reaches the ocean
    tot_o = float((y * rm.area_o * rm.wet_o).sum())
    assert abs(tot_a - tot_o) / abs(tot_a) < 1e-14

    for spread in (True, False):
        y, _ = rm.to_ocean(dx, np, spread=spread)
        lhs = float((y * dy * rm.wet_o).sum())
        rhs = float((dx * rm.to_ocean_ad(dy, np, spread=spread)).sum())
        assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30) < 1e-13

    dg = rng.normal(5.0, 3.0, size=(g.ny, g.nx))
    df = rng.normal(0.0, 1.0, size=n)
    lhs2 = float((rm.to_atmosphere(dg, np) * df).sum())
    rhs2 = float((dg * rm.to_atmosphere_ad(df, np)).sum())
    assert abs(lhs2 - rhs2) / max(abs(lhs2), abs(rhs2), 1e-30) < 1e-13
