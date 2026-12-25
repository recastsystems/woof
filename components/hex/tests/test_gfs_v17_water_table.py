"""The gfs_v17 start's water table is in balance with its deepest soil layer (0.7.5 known issue: an ICON start's
1-2 m layer wetted from 0.340 to 0.385 in 6 h, pulled by the cold start's 2.5 m water table on every land cell)."""
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
gfs_v17_start_engine = pytest.importorskip("woof.gfs_v17_start")

from woof.hex import gfs_v17_water_table as wt


def _table():
    import woof
    path = Path(woof.__file__).resolve().parent / "data" / "gfs_v17" / "noahmptable.tbl"
    return path, gfs_v17_start_engine.read_noahmp_table(path)


def _qin(smc4, stype, vtype, zwt, table, dt=450.0):
    """Noah-MP groundwater's recharge (mm s-1, positive into the aquifer) for a water table below the soil column,
    written from the routine (iopt_run 1): head of the water table against the 1-2 m layer's node at 1.5 m.  The
    conductivity factor is left at the saturated one: only the sign and the zero matter here."""
    k = np.asarray(stype) - 1
    smcmax = np.where(np.asarray(vtype) == table["isurban"], 0.45, table["smcmax"][k])
    s = np.clip(np.asarray(smc4) / smcmax, 0.01, 1.0)
    smpfz = np.maximum(-120000.0, 0.8 * (-table["psisat"][k] * 1000.0 * s ** (-table["bexp"][k])))
    ka = table["dksat"][k] * 1000.0
    qin = -ka * (-np.asarray(zwt) * 1000.0 - (smpfz - 1500.0)) / ((np.asarray(zwt) - 1.5) * 1000.0)
    return np.clip(qin, -10.0 / dt, 10.0 / dt)


def _start(path, smc4, stype, vtype, land):
    n = len(smc4)
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", n)
        cold = {"gfs_zwtxy": 2.5, "gfs_waxy": 4900.0, "gfs_wtxy": 4900.0}
        for name, value in cold.items():
            d.createVariable(name, "f8", ("nCells",))[:] = np.where(land, value, 9.99e20)
        d.createVariable("gfs_smc4", "f8", ("nCells",))[:] = smc4
        d.createVariable("gfs_stype", "f8", ("nCells",))[:] = stype
        d.createVariable("gfs_vtype", "f8", ("nCells",))[:] = vtype


def test_the_cold_start_water_table_pulls_a_dry_deep_layer(monkeypatch):
    """What the defect was: 2.5 m on every land cell feeds a loam or clay deep layer below about 3/4 of saturation."""
    _, table = _table()
    # STATSGO 6 loam and 12 clay at the ICON start's 1-2 m land mean (0.340), and a dry sand
    qin = _qin([0.34, 0.34, 0.08], [6, 12, 1], [10, 10, 10], [2.5, 2.5, 2.5], table)
    assert qin[0] < 0 and qin[1] < 0 and qin[2] < 0          # up into the layer: it wets


def test_balanced_water_table_zeroes_the_flux():
    _, table = _table()
    rng = np.random.default_rng(7)
    stype = rng.integers(1, 13, 400)
    smcmax = table["smcmax"][stype - 1]
    smc4 = smcmax * rng.uniform(0.25, 0.98, 400)
    vtype = np.full(400, 10)
    zwt, wa, ok = wt.balanced_water_table(smc4, stype, vtype, table)
    assert ok.all()
    inside = (wa > wt.WA_MIN_MM) & (wa < wt.WA_MAX_MM)
    assert inside.sum() > 50
    # the aquifer and the table agree as the routine reads them: zwt = (2 + 25) - wa / 1000 / 0.2
    assert np.allclose(zwt, 27.0 - wa / 1000.0 / 0.2)
    # no flux where the balance is inside the aquifer's range; below the soil column everywhere
    assert np.max(np.abs(_qin(smc4[inside], stype[inside], vtype[inside], zwt[inside], table))) < 1e-9
    assert zwt.min() > 2.0 and zwt.max() <= 27.0
    # wetter than balance with 2.0 m: as shallow as the routine keeps the table below the soil; drier: deeper
    wet = wt.balanced_water_table([table["smcmax"][5]], [6], [10], table)
    dry = wt.balanced_water_table([0.2 * table["smcmax"][11]], [12], [10], table)
    assert wet[1][0] == wt.WA_MAX_MM and abs(wet[0][0] - 2.005) < 1e-12
    assert dry[1][0] == wt.WA_MIN_MM and dry[0][0] == 27.0


def test_glacier_and_unknown_soil_keep_the_cold_start():
    _, table = _table()
    zwt, wa, ok = wt.balanced_water_table([0.3, 0.3, 0.3], [6, 0, 6], [table["isice"], 10, 10], table)
    assert list(ok) == [False, False, True]
    assert np.isnan(zwt[:2]).all()


def test_the_rainforest_keeps_its_water_below_the_soil():
    """THE BREAKAGE THIS PREVENTS: at the end of the dry season the 1-2 m soil of the Amazon forest is dry in the analysis, the
    balance put its water table tens of metres down and the trees ran out of water: single cells 9 K hotter by the afternoon."""
    _, table = _table()
    dry, wet = 0.45 * table["smcmax"][5], 0.97 * table["smcmax"][5]
    zwt, wa, ok = wt.balanced_water_table([dry, dry, wet, wet], [6] * 4, [wt.RAINFOREST, 10, wt.RAINFOREST, 10], table)
    assert ok.all() and zwt[0] == 2.5 and wa[0] == wt.COLD_WA_MM and zwt[1] > 5.0
    assert zwt[2] == zwt[3] < 2.5                                       # wetter than that: the balance, as elsewhere


def test_the_start_file_is_balanced_in_place(tmp_path, monkeypatch):
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")            # the default run; the battery is strict
    monkeypatch.delenv(wt.UFS_SWITCH, raising=False)
    monkeypatch.delenv(wt.BALANCE_SWITCH, raising=False)
    path, table = _table()
    start = tmp_path / "x.physics-init.nc.gfs_v17.nc"
    land = np.array([True, True, True, False])
    smc4 = np.array([0.34, 0.36, 0.40, 9.99e20])
    stype = np.array([6, 12, 3, 0])
    vtype = np.array([10, 7, table["isice"], 17])
    _start(start, smc4, stype, vtype, land)
    entry = wt.balance_start(start, path)
    assert entry["land_cells"] == 3 and entry["cells_set"] == 2
    with netCDF4.Dataset(start) as d:
        zwt, wa, wtx = (np.asarray(d[n][:]) for n in ("gfs_zwtxy", "gfs_waxy", "gfs_wtxy"))
    assert np.allclose(wa[:2], wtx[:2]) and np.allclose(zwt[:2], 27.0 - wa[:2] / 200.0)
    assert (2.005 < zwt[:2]).all() and (zwt[:2] < 27.0).all()
    assert np.max(np.abs(_qin(smc4[:2], stype[:2], vtype[:2], zwt[:2], table))) < 1e-9
    assert abs(_qin(smc4[1], 12, 7, 2.5, table)) > 1e-4            # the cold start's 2.5 m moved this one
    assert zwt[2] == 2.5 and wa[2] == 4900.0                  # glacier: the cold start's
    assert zwt[3] == 9.99e20 and wa[3] == 9.99e20             # off land: untouched
    assert "balance" in wt.first_line(entry)


@pytest.mark.parametrize("mode,env", [("strict", {}), ("fast", {"WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE": "0"}),
                                      ("fast", {"GPUWM_HEX_GFS_V17_UFS_WATER_TABLE": "1"})])
def test_strict_numerics_and_the_switches_keep_the_ufs_cold_start(tmp_path, monkeypatch, mode, env):
    """Strict numerics and either switch leave the start file untouched, as in 0.7.13."""
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", mode)
    for name in (wt.UFS_SWITCH, wt.BALANCE_SWITCH):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    path, table = _table()
    start = tmp_path / "x.gfs_v17.nc"
    _start(start, np.array([0.34]), np.array([6]), np.array([10]), np.array([True]))
    before = start.read_bytes()
    entry = wt.balance_start(start, path)
    assert entry["rule"] == "ufs-cold-start" and start.read_bytes() == before
    assert "2.5 m" in wt.first_line(entry)


def test_the_start_door_balances_every_start():
    """The door balances the start after the engine writes it (or the cache restores it), for every source: the
    passthrough GFS start and the builder's starts take the same cold start."""
    import inspect
    from woof.hex import gfs_v17_start
    body = inspect.getsource(gfs_v17_start.prepare_gfs_v17_init)
    assert body.index("balance_start(start, table)") > body.index("_try_restore_companion")
    assert "water_table=water_table" in body
