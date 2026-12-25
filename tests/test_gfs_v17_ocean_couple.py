# SPDX-License-Identifier: Apache-2.0
"""The opt-in gfs_v17 coupled ocean (woof.core.gfs_v17_ocean_coupler), on the CPU.

What each test prevents:
* a run without WOOF_GFS_V17_OCEAN_GRID importing or running any of the coupler (the default must not move);
* a coupled request that cannot be honoured (no woof global, no grid file, an unknown hand-over mode, a run split
  over several cards, a resume of an uncoupled checkpoint) going on as something else instead of stopping by name;
* a coupled run resumed from its checkpoint going on with another ocean than the one it had;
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
            "assert h._ocean_of_checkpoint({}) is None\n"
            "assert h._ocean_mark(types.SimpleNamespace(ocean=None), {'a': 1}) == {'a': 1}\n"
            "assert 'woof.core.gfs_v17_ocean_coupler' not in sys.modules, 'coupler imported with the word off'\n"
            "assert not any(m.startswith('arwen_global') for m in sys.modules)\n")
    env = {k: v for k, v in __import__("os").environ.items() if k != WORD}
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_resumes_that_would_be_another_forecast_stop_by_name(monkeypatch):
    monkeypatch.delenv(WORD, raising=False)
    assert host_mod._ocean_of_checkpoint({"a": 1}) is None        # an uncoupled checkpoint, uncoupled run: goes on
    with pytest.raises(ValueError, match="holds no ocean state"):
        host_mod._ocean_of_checkpoint({"ocean_coupled": True})    # written before the ocean kept its state
    monkeypatch.setenv(WORD, "/nonexistent/grid.npz")
    with pytest.raises(ValueError, match="without the coupled ocean"):
        host_mod._ocean_of_checkpoint({"a": 1})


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
    with pytest.raises(RuntimeError, match="gpuwm-global"):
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
    assert "_host._ocean_resume(self, ocean_state)" in inspect.getsource(GfsV17HostF32.restore_state)
    assert "return _ocean_mark(self, {" in inspect.getsource(host_mod.GfsV17Host.export_state)
    assert "_ocean_resume(self, ocean_state)" in inspect.getsource(host_mod.GfsV17Host.restore_state)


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


def _small_coupler(tmp_path, monkeypatch):
    """A whole coupler on the CPU: an idealized tripolar grid written to a file, an MPAS-like column set on
    the ocean's own T points (a strip of land among them), a pool with polar ice and air colder than freezing."""
    pytest.importorskip("arwen_global.ocean_dyn.tripolar", reason="needs gpuwm-global beside the engine")
    from woof.globe.ocean_dyn.tripolar import idealized_tripolar
    from woof.core.gfs_v17_ocean_coupler import GfsV17OceanCoupler, OceanCouplerConfig

    g = idealized_tripolar(nx=24, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, depth_m=1500.0)
    path = tmp_path / "grid.npz"
    g.write(path)
    lat = np.asarray(g.lat_t2, dtype=np.float64).ravel()
    lon = np.asarray(g.lon_t2, dtype=np.float64).ravel() % 360.0
    n = lat.size
    area = np.asarray(g.area, dtype=np.float64).ravel().copy()
    land = ~np.asarray(g.wet, dtype=bool).ravel()
    sst = np.where(lat > 50.0, 271.5, 273.15 + 20.0 * np.cos(np.radians(lat)) ** 2)
    polar = lat > 50.0
    pool = {
        "land_area_fraction": land.astype(float), "lake_area_fraction": np.zeros(n),
        "sea_surface_temperature": sst.copy(), "reference_sea_surface_temperature": sst.copy(),
        "surface_skin_temperature_over_water": sst.copy(),
        "sea_ice_area_fraction_of_sea_area_fraction": np.where(polar, 0.6, 0.0),
        "sea_ice_thickness": np.where(polar, 0.8, 0.0), "surface_skin_temperature_over_ice": np.full(n, 250.0),
        "water_equivalent_accumulated_snow_depth_over_ice": np.where(polar, 20.0, 0.0),
        "air_temperature_at_surface_adjacent_layer": np.where(polar, 245.0, sst - 1.0),
        "air_pressure_at_surface_adjacent_layer": np.full(n, 1.0e5),
        "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer": np.full(n, 0.002),
        "x_wind_at_surface_adjacent_layer": np.full(n, 6.0), "y_wind_at_surface_adjacent_layer": np.full(n, -3.0),
        "kinematic_surface_upward_sensible_heat_flux_over_water": np.full(n, 0.05),
        "kinematic_surface_upward_latent_heat_flux_over_water": np.full(n, 4.0e-5),
        "surface_wind_stress_over_water": np.full(n, 0.05),
        "surface_longwave_emissivity_over_water": np.full(n, 0.97),
        "surface_downwelling_longwave_flux": np.full(n, 180.0), "surface_downwelling_shortwave_flux": np.full(n, 0.0),
        "surface_net_downwelling_shortwave_flux": np.full(n, 0.0),
        "nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep": np.full(n, 0.0),
        "precipitation_type": np.zeros(n),
        "kinematic_surface_upward_sensible_heat_flux_over_ice": np.full(n, 0.02),
        "kinematic_surface_upward_latent_heat_flux_over_ice": np.full(n, 0.0),
        "surface_wind_stress_over_ice": np.full(n, 0.03), "min_sea_ice_area_fraction": 0.15,
        "x_ocean_current": np.zeros(n), "y_ocean_current": np.zeros(n), "area_type": np.where(land, 1.0, 0.0),
    }
    cfg = OceanCouplerConfig(grid_path=str(path), dt_ocean_s=720.0, mevp_subcycles=10, use_cuda_mevp=False)
    return GfsV17OceanCoupler(config=cfg, atm_lat_deg=lat, atm_lon_deg=lon, atm_area_m2=area, pool=pool, xp=np), pool


def test_ice_brine_reaches_the_ocean_once(tmp_path, monkeypatch):
    """THE BREAKAGE: the ice's frozen water leaves the ocean through the freshwater flux (fw_to_ocn = -rho_ice dV),
    which the ocean's virtual salt flux already turns into s_ref rho_ice dV / (rho0 dt); 3.0.9 also handed the
    ocean the ice growth, which it adds as (s_ref - s_ice) rho_ice dV / (rho0 dt) again: brine counted twice.
    What the ocean takes from the ice per step must be s_ref (-fw_ice) / rho0 - s_ice rho_ice dV / (rho0 dt)."""
    c, pool = _small_coupler(tmp_path, monkeypatch)
    p = c.ocean_params
    rho0 = 1035.0
    seen = []
    step = c.ocean_model.step

    def spy(st, fc, *a, **k):
        seen.append({"fc": dict(fc), "fw_ice": c._ice_fw_ocn.copy(), "dv": c._ice_vol_chg.copy()})
        return step(st, fc, *a, **k)

    c.ocean_model.step = spy
    for kdt in range(1, 4):
        c.after_step(pool, dt=720.0, kdt=kdt)
    assert len(seen) == 3
    last = seen[-1]
    fc, fw_ice, dv = last["fc"], last["fw_ice"], last["dv"]
    assert np.abs(dv).max() > 0.0, "the ice did not change: the test cannot see the brine"
    dt = c.dt_ocean
    # the salt the ocean's virtual flux makes of what the coupler handed over for the ice (model.py's formula)
    from_ice = (-p.s_ref * fw_ice / rho0 + np.asarray(fc.get("salt_flux", 0.0))
                + (p.s_ref - p.s_ice) * (p.rho_ice / rho0) * np.asarray(fc.get("ice_growth_m", 0.0)) / dt)
    want = -p.s_ref * fw_ice / rho0 - p.s_ice * (p.rho_ice / rho0) * dv / dt
    np.testing.assert_allclose(from_ice, want, rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize("word_set", [True, False])
def test_a_resumed_coupled_run_ends_word_for_word_like_the_uninterrupted_one(tmp_path, monkeypatch, word_set):
    """Five atmosphere steps of 240 s, a checkpoint between two couplings, a new process's coupler, seven more."""
    import pickle
    import types
    import woof.core.gfs_v17_ocean_coupler as oc
    whole, pool = _small_coupler(tmp_path, monkeypatch)
    lat, lon, area = whole.remap.lat_a.copy(), whole.remap.lon_a.copy(), whole.remap.area_a.copy()
    monkeypatch.setenv(WORD, "x") if word_set else monkeypatch.delenv(WORD, raising=False)
    for kdt in range(1, 6):
        whole.after_step(pool, dt=240.0, kdt=kdt)
    assert whole.couplings == 1 and 0.0 < whole._acc_time_s < whole.dt_ocean
    payload = host_mod._ocean_mark(types.SimpleNamespace(ocean=whole), {"arrays": {k: np.array(v) for k, v in pool.items()}})
    payload = pickle.loads(pickle.dumps(payload, protocol=5))
    for kdt in range(6, 13):
        whole.after_step(pool, dt=240.0, kdt=kdt)

    f = {k: v.copy() for k, v in payload["arrays"].items()}
    f["min_sea_ice_area_fraction"] = 0.15
    started = {**f, "sea_surface_temperature": f["sea_surface_temperature"] + 3.0}     # a start of its own
    host = types.SimpleNamespace(f=started, cp=np, ocean=None, _lat_rad_host=None, _lon_rad_host=None)
    f.update(latitude=np.radians(lat), longitude=np.radians(lon), cell_area=area)
    started.update(latitude=np.radians(lat), longitude=np.radians(lon), cell_area=area)
    monkeypatch.setattr(oc.GfsV17OceanCoupler, "from_host", classmethod(lambda cls, h, cfg: cls(
        config=cfg, atm_lat_deg=lat, atm_lon_deg=lon, atm_area_m2=area, pool=h.f, xp=np)))
    if word_set:
        host.ocean = oc.GfsV17OceanCoupler.from_host(host, whole.cfg)
    host_mod._ocean_resume(host, host_mod._ocean_of_checkpoint(payload))
    host.f = f
    for kdt in range(6, 13):
        host.ocean.after_step(f, dt=240.0, kdt=kdt)
    assert host.ocean.couplings == whole.couplings == 4
    for name in whole.ocean_state:
        np.testing.assert_array_equal(host.ocean.ocean_state[name], whole.ocean_state[name], err_msg=name)
    for name in whole.ice_state:
        np.testing.assert_array_equal(host.ocean.ice_state[name], whole.ice_state[name], err_msg=name)
    for name, value in pool.items():
        np.testing.assert_array_equal(f[name], value, err_msg=name)


def test_a_resume_with_another_ocean_step_or_grid_stops_by_name(tmp_path, monkeypatch):
    c, pool = _small_coupler(tmp_path, monkeypatch)
    state = c.export_state()
    with pytest.raises(ValueError, match="dt_ocean_s = 360.0"):
        c.restore_state({**state, "settings": {**state["settings"], "dt_ocean_s": 360.0}})
    with pytest.raises(ValueError, match="ocean grid is not the checkpoint's"):
        c.restore_state({**state, "identity": {**state["identity"], "ocean_grid": "other"}})


def test_ice_density_must_be_the_sea_ice_own(tmp_path, monkeypatch):
    pytest.importorskip("arwen_global.ocean_dyn.tripolar", reason="needs gpuwm-global beside the engine")
    from woof.globe.ocean_dyn import model as M

    real = M.OceanParams

    def odd(*a, **k):
        return real(*a, **{**k, "rho_ice": float("nan")})

    monkeypatch.setattr(M, "OceanParams", odd)
    with pytest.raises(ValueError, match="ice density"):
        _small_coupler(tmp_path, monkeypatch)


def test_range_check_writes_every_coupling_and_stops_on_non_finite(tmp_path, monkeypatch):
    """WOOF_GFS_V17_OCEAN_CHECK (off by default): one line per coupling with the ranges, north-fold row included;
    a non-finite ocean value stops the run at that coupling instead of reaching the atmosphere."""
    import json as _json
    c, pool = _small_coupler(tmp_path, monkeypatch)
    c.cfg.check_path = str(tmp_path / "check.jsonl")
    for kdt in range(1, 3):
        c.after_step(pool, dt=720.0, kdt=kdt)
    rows = [_json.loads(x) for x in open(c.cfg.check_path)]
    assert [r["coupling"] for r in rows] == [1, 2]
    for r in rows:
        assert r["nonfinite"] == {} and r["north_fold_sst_c"] is not None
        assert -2.5 < r["sst_c"][0] <= r["sst_c"][1] < 40.0 and 0.0 <= r["ice_fraction"][0] <= r["ice_fraction"][1] <= 1.0
    c.ocean_state["theta"][0, 3, 3] = np.nan
    with pytest.raises(FloatingPointError, match="after coupling 3"):
        c.after_step(pool, dt=720.0, kdt=3)


def test_range_check_is_off_by_default(monkeypatch):
    monkeypatch.delenv("WOOF_GFS_V17_OCEAN_CHECK", raising=False)
    from woof.core.gfs_v17_ocean_coupler import OceanCouplerConfig
    assert OceanCouplerConfig(grid_path="x").check_path is None


def test_range_check_stops_on_values_no_ocean_can_hold(tmp_path, monkeypatch):
    """THE BREAKAGE: a quarter-degree coupled run (3 Dec 2026) went to 1,383 psu and 488 m of ice at one coupling,
    all finite, and the check let them reach the atmosphere; a value outside _CHECK_LIMITS now stops the run there,
    naming the coupling and where the thickest ice and fastest current are."""
    import json as _json
    c, pool = _small_coupler(tmp_path, monkeypatch)
    c.cfg.check_path = str(tmp_path / "check.jsonl")
    c.after_step(pool, dt=720.0, kdt=1)
    row = _json.loads(open(c.cfg.check_path).readline())
    assert row["out_of_range"] == {} and len(row["ice_thickness_max_at"]) == 2
    assert abs(sum(row["ice_volume_km3_nh_sh"]) - row["ice_volume_km3"]) <= 1e-9 * max(row["ice_volume_km3"], 1.0)
    j, i = np.argwhere(c.grid.wet)[0]
    c.ocean_state["salt"][0, j, i] = 1383.0
    with pytest.raises(FloatingPointError, match="no ocean can hold after coupling 2"):
        c.after_step(pool, dt=720.0, kdt=2)


def test_ice_drag_reaches_the_ocean_as_the_ice_velocity_not_an_explicit_stress(tmp_path, monkeypatch):
    """THE BREAKAGE: the explicit ice-ocean stress overshot the ice in the ocean's 2 m top layer under strong drift
    (1.65 m s-1 under ice moving at 1 m s-1 after one 720 s step); the ocean now takes the ice velocity
    and applies the drag implicitly, so the stress must not also be in taux/tauy."""
    c, pool = _small_coupler(tmp_path, monkeypatch)
    seen = []
    step = c.ocean_model.step

    def spy(st, fc, *a, **k):
        seen.append({"fc": dict(fc), "u_ice": c.ice_state["u_ice"].copy(), "tau_x": c._ice_tau_x.copy()})
        return step(st, fc, *a, **k)

    c.ocean_model.step = spy
    for kdt in range(1, 4):
        c.after_step(pool, dt=720.0, kdt=kdt)
    last = seen[-1]
    assert "ice_u" in last["fc"] and "ice_v" in last["fc"]
    np.testing.assert_array_equal(np.asarray(last["fc"]["ice_u"]), last["u_ice"])
    assert np.abs(last["tau_x"]).max() > 0.0, "the ice exerted no stress: the test cannot see where it went"
    # taux carries only the open-water air stress: the same with the ice's stress zeroed beforehand
    (tmp_path / "c").mkdir()
    c3, pool3 = _small_coupler(tmp_path / "c", monkeypatch)
    got = []
    step3 = c3.ocean_model.step

    def spy3(st, fc, *a, **k):
        got.append(np.asarray(fc["taux"]).copy())
        return step3(st, fc, *a, **k)

    c3.ocean_model.step = spy3
    for kdt in range(1, 4):
        c3._ice_tau_x = c3._ice_tau_x * 0.0 + 1.0e3
        c3.after_step(pool3, dt=720.0, kdt=kdt)
    assert np.abs(got[-1]).max() < 1.0e2


def test_an_ocean_with_explicit_ice_drag_is_refused_by_name(monkeypatch):
    pytest.importorskip("arwen_global.ocean_dyn.tripolar", reason="needs gpuwm-global beside the engine")
    from woof.globe.ocean_dyn import model as OM
    from woof.core import gfs_v17_ocean_coupler as C
    monkeypatch.setattr(OM, "ICE_DRAG_IMPLICIT", False)
    with pytest.raises(RuntimeError, match="gpuwm-global 0.5.1 or later"):
        C._ocean_modules()


def test_the_implicit_drag_texts_state_the_one_step_case_and_no_coupled_outcome():
    """The CHANGELOG entry, the coupler's refusal comment and the drag test above state the one-step overshoot that
    gpuwm-global's test case measures, and no coupled-run outcome.

    THE BREAKAGE IT PREVENTS: these texts once named a 91 h quarter-degree coupled blow-up as what the explicit drag
    caused.  No run has shown that: the fixed run at that shape had not been made when they were written, and no run
    has isolated the drag as the cause.  A user reading them would take the coupled blow-up as cured.  When a run at
    that shape ends clean with the fix, the sentence may come back with that run cited, and this list loses its
    entries.  (The range check's own comment keeps the run's values: it states what the check stops, which the run
    showed.)
    """
    import re
    from pathlib import Path

    from woof.core import gfs_v17_ocean_coupler as cpl

    root = Path(__file__).resolve().parents[1]
    changelog = root / "CHANGELOG.md"
    if not changelog.is_file():
        pytest.skip("run from a source tree: CHANGELOG.md is not beside the tests")
    # an entry is one list item, wrapped over several lines
    items = re.split(r"\n(?=- |\n|## )", changelog.read_text(encoding="utf-8"))
    from _woof_snapshot import rules
    entry = next((item for item in items if "sea ice drags the ocean implicitly" in " ".join(item.split())), None)
    if entry is None and rules():
        entry = "1.65 m"   # Recast WOOF's CHANGELOG links to the engine's notes; the two texts below ship here
    source = Path(cpl.__file__).read_text(encoding="utf-8")
    start = source.index("# THE BREAKAGE THIS PREVENTS: an ocean that takes the moving ice's stress explicitly")
    refusal = source[start:source.index("if not getattr(model, \"ICE_DRAG_IMPLICIT\"", start)]
    doc = test_ice_drag_reaches_the_ocean_as_the_ice_velocity_not_an_explicit_stress.__doc__
    for name, text in (("CHANGELOG entry", entry), ("coupler refusal comment", refusal), ("drag test", doc)):
        flat = " ".join(text.split())
        for unshown in ("91 h", "90.6 h", "1,383", "2.4e7", "went unstable", "blew up", "blow-up"):
            assert unshown not in flat, f"the {name} claims {unshown!r}, which no run with the fix has shown"
        assert "1.65 m" in flat, f"the {name} must state the measured one-step overshoot"
