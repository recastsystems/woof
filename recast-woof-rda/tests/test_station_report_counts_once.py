"""One station report enters the cost once, and all reports of one station in a window weigh as much as one.

Until 1.2.11 every 5-minute slot of the 4D-Var took every report within 20 minutes of it with its full weight: 5.7 times per
station with the public build-obs file, 14 times per station of the other networks and 8 per airport on 20 Aug 2026 18Z.
The fast engine's station step took a station's reports within 30 minutes as independent stations."""
import datetime as dt
import importlib
import sys
from collections import Counter
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

from woof_rda.engines.fourdvar import runner

T0 = dt.datetime(2026, 8, 20, 18, 0, tzinfo=dt.timezone.utc)
EP = T0.timestamp()
SLOTS = [EP - 900.0, EP - 600.0, EP - 300.0, EP]
ROWS = [  # station, minutes from T0, temperature there or not
    ("CW01", -36, 1), ("CW01", -19, 1), ("CW01", -13, 1), ("CW01", -8, 0), ("CW01", -4, 1), ("CW01", 1, 1),
    ("KMCO", -7, 1), ("MCO", -7, 1), ("KMCO", 19, 1),
    ("KTPA", -8, 1),
    ("HELD", -5, 1),
]


@pytest.fixture
def window(tmp_path, monkeypatch):
    """The slots the 4D-Var makes of ROWS (one cell per station; HELD is a held-back station)."""
    lat = {"CW01": 27.1, "KMCO": 27.2, "MCO": 27.2, "KTPA": 27.3, "HELD": 27.4}
    n = len(ROWS)
    np.savez(tmp_path / "surface_dense_a.npz", station=np.array([r[0] for r in ROWS]), epoch=EP + 60.0 * np.array([r[1] for r in ROWS]),
             lat=np.array([lat[r[0]] for r in ROWS]), lon=np.full(n, -81.0), split_withheld=np.array([int(r[0] == "HELD") for r in ROWS]),
             T2m_k=np.array([300.0 + r[1] if r[2] else np.nan for r in ROWS]), qv2m=np.full(n, 0.016), u10=np.full(n, 2.0), v10=np.full(n, 1.0))
    cp = ModuleType("cupy")
    cp.asarray, cp.float32, cp.int32 = (lambda a, dtype=None: np.asarray(a, dtype=dtype)), np.float32, np.int32
    fast, ops = ModuleType("multi_radar_obs_gpu"), ModuleType("all7_obs_operators_gpu")
    fast.build_obs_interp3d, fast.station_on_model_ground = None, lambda elev, geom, cells: np.ones(len(cells), dtype=bool)
    fast.station_cells = lambda geom, tree, lats, lons, cos_ref, networks=None: tree.query(np.column_stack([np.asarray(lats), np.asarray(lons)]), k=1)
    for name in ("DenseSurfaceObs", "GoesGlmSlotObs", "UpperAir3DObs"):
        setattr(ops, name, lambda **kw: NS(**kw))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setitem(sys.modules, "woof_rda.engines.fast.multi_radar_obs_gpu", fast)
    monkeypatch.setitem(sys.modules, "woof_rda.engines.fourdvar.all7_obs_operators_gpu", ops)
    tree = NS(query=lambda pts, k=1: (np.zeros(len(pts)), np.round((np.asarray(pts)[:, 0] - 27.0) * 10).astype(np.int64)))
    geom = NS(lat_deg=np.full(4, 27.2), bdyWeight=NS(get=lambda: np.ones(10)))
    return runner._load_optional_aux_obs(tmp_path, geom, tree, SLOTS[0], T0, SLOTS, {}, 1.0, 1.0)


def test_a_report_enters_one_slot_the_nearest_to_its_time(window):
    seen = Counter()
    assert window["sfc_slots"][3] is None                                    # only reports from after the analysis were nearest to it
    for ep, s in zip(SLOTS[:3], window["sfc_slots"]):
        for t, ok in zip(s.t_obs, s.valid_t):
            if ok > 0:
                when = EP + 60.0 * (float(t) - 300.0)             # the made-up temperature tells the report's time
                seen[round(float(t) - 300.0)] += 1
                assert abs(when - ep) == min(abs(when - x) for x in SLOTS)
    assert seen == {-19: 1, -13: 1, -4: 1, -7: 2, -8: 1}                    # -7: two rows, KMCO and MCO; -36 is too old
    assert sum(window["sfc_info"]["obs_per_slot"]) == 7                      # ten rows of stations it may use, one too old, two too late


def test_no_report_from_after_the_analysis(window):
    """Two analyses of one hour share --out-dir: the 18:15 one opened the file the 18:45 one wrote (half of its reports later)."""
    assert max(float(t) for s in window["sfc_slots"][:3] for t in s.t_obs if np.isfinite(t)) <= 300.0
    assert list(runner.nearest_slot(EP + np.array([-1200.0, 0.0, 1.0, 1200.0, np.nan]), SLOTS, 1200.0)) == [0, 3, -1, -1, -1]


def test_all_reports_of_a_station_weigh_as_much_as_one(window):
    for quantity in ("valid_t", "valid_qv", "valid_uv"):
        total = Counter()
        for s in window["sfc_slots"][:3]:
            for cell, w in zip(s.cell_idx, getattr(s, quantity)):
                total[int(cell)] += float(w)
        assert total == pytest.approx({1: 1.0, 2: 1.0, 3: 1.0}), quantity          # CW01, KMCO with MCO, KTPA
        assert window["sfc_info"]["station_weights"][quantity] == pytest.approx(3.0)


def test_the_station_cost_does_not_depend_on_how_often_a_station_reports():
    j = lambda n: sum(float(np.sum(w)) * 0.5 * 2.0**2 for w in runner.share_between_reports([["CW01"]] * n, [np.ones(1)] * n))
    assert j(1) == pytest.approx(j(4)) == pytest.approx(j(20)) == pytest.approx(2.0)
    assert runner.share_between_reports([], []) == []


@pytest.fixture
def fast_solver(monkeypatch):
    """The fast engine's solver module, imported without a card; what was imported before is put back afterwards."""
    pytest.importorskip("netCDF4")
    own = "woof_rda.engines.fast."
    before = {k: m for k, m in sys.modules.items() if k.startswith(own)}
    for k in before:
        del sys.modules[k]
    monkeypatch.setitem(sys.modules, "cupy", MagicMock())
    try:
        mod = importlib.import_module(own + "nl4dvar_solver_gpu")
        mod.station_on_model_ground = lambda elev, geom, cells: np.ones(len(cells), dtype=bool)
        for name, stand_in in (("density_that_keeps_surface_pressure", lambda rho, *a: rho), ("water_of", lambda *a: 0.0),
                               ("layer_depth", lambda *a: 1.0),
                               ("without_column_convergence", lambda db, du, *a, **k: (du, 0.0, 0.0, {}))):
            if hasattr(mod, name):                    # the column's mass and its flow have their own tests
                setattr(mod, name, stand_in)
        yield mod
    finally:
        package = importlib.import_module("woof_rda.engines.fast")
        for k in [k for k in sys.modules if k.startswith(own)]:
            del sys.modules[k]
            if hasattr(package, k[len(own):]):
                delattr(package, k[len(own):])
        sys.modules.update(before)
        for k, m in before.items():
            setattr(package, k[len(own):], m)


def test_fast_engine_takes_one_report_per_station_the_nearest_to_the_analysis(tmp_path, fast_solver):
    import netCDF4 as nc

    step = fast_solver.apply_meso_asos_dual_3dvar
    lat, lon = np.array([27.0, 27.5, 28.0, 28.5]), np.full(4, -81.0)
    with nc.Dataset(tmp_path / "in.nc", "w") as d:
        for k, v in (("Time", 1), ("nCells", 4), ("nLev", 6), ("nEdges", 1), ("TWO", 2)):
            d.createDimension(k, v)
        for name, val in (("theta", 300.0), ("qv", 0.015), ("rho", 1.1)):
            d.createVariable(name, "f4", ("Time", "nCells", "nLev"))[:] = val
        d.createVariable("u", "f4", ("Time", "nEdges", "nLev"))[:] = 0.0
        for name, val in (("t2m", 300.0), ("q2", 0.015), ("u10", 0.0), ("v10", 0.0)):
            d.createVariable(name, "f4", ("Time", "nCells"))[:] = val
        d.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = [[1, 2]]
        d.createVariable("angleEdge", "f8", ("nEdges",))[:] = 0.0

    def analysis(rows):
        f = tmp_path / f"obs{len(rows)}.nc4"
        with nc.Dataset(f, "w") as d:
            d.createDimension("n", len(rows))
            m, o = d.createGroup("MetaData"), d.createGroup("ObsValue")
            cell = {"KMCO": 1, "MCO": 1, "KTPA": 2}
            for name, v in (("latitude", [lat[cell[r[0]]] for r in rows]), ("longitude", [-81.0] * len(rows)), ("dateTime", [EP + 60.0 * r[1] for r in rows])):
                m.createVariable(name, "f8", ("n",))[:] = v
            m.createVariable("stationIdentification", str, ("n",))[:] = np.array([r[0] for r in rows], dtype=object)
            for name, k in (("airTemperature", 300.0), ("specificHumidity", 0.015), ("windEastward", 0.0), ("windNorthward", 0.0)):
                o.createVariable(name, "f8", ("n",))[:] = [k + (r[2] if name == "airTemperature" else 0.0) for r in rows]
        geom = NS(nCells=4, lat_deg=lat, lon_deg=lon, bdyWeight=NS(get=lambda: np.ones(4)))
        tree = NS(query=lambda pts, k=1: (np.zeros(len(pts)), np.argmin(np.abs(np.asarray(pts)[:, :1] - lat[None]), axis=1)))
        out = tmp_path / f"out{len(rows)}.nc"
        diag = step(tmp_path / "in.nc", out, f, geom, tree, EP)
        with nc.Dataset(out) as d:
            return np.asarray(d["t2m"][0], dtype=np.float64), diag

    once, d1 = analysis([("KMCO", -3, 2.0), ("KTPA", -5, -1.0)])
    often, d2 = analysis([("MCO", -23, 0.5), ("KMCO", -3, 2.0), ("KMCO", 17, 1.0), ("KTPA", -25, 0.0), ("KTPA", -5, -1.0)])
    assert np.allclose(once, often, atol=1e-4) and once[1] > 300.5 > once[2]
    assert d1["n_train_T"] == d2["n_train_T"] == 2
    # one file serves the cycles of its hour: at 18:00 the report of 18:02 is not yet made, nearest though it is
    later, d3 = analysis([("KMCO", -3, 2.0), ("KTPA", -5, -1.0), ("KMCO", 2, 9.0), ("KTPA", 1, 9.0)])
    assert np.allclose(once, later, atol=1e-4) and d3["n_train_T"] == 2


def test_the_receipts_fit_reads_the_reports_of_all_slots(tmp_path):
    """Airports report some minutes before the hour, so the slot at T0 can be empty: the fit must not be empty with it."""
    import netCDF4 as nc

    class Arr(np.ndarray):
        def get(self):
            return np.asarray(self)

    arr = lambda *v: np.array(v, dtype=np.float32).view(Arr)
    slot = lambda cells, t: NS(n_obs=len(cells), cell_idx=np.array(cells, dtype=np.int32).view(Arr), t_obs=arr(*t), qv_obs=arr(*[0.016] * len(cells)),
                               u_obs=arr(*[1.0] * len(cells)), v_obs=arr(*[0.0] * len(cells)), valid_t=arr(*[1.0] * len(cells)),
                               valid_qv=arr(*[1.0] * len(cells)), valid_uv=arr(*[0.0] * len(cells)), bias_t=arr(*[0.5] * len(cells)),
                               bias_qv=arr(*[0.0] * len(cells)), bias_u=arr(*[0.0] * len(cells)), bias_v=arr(*[0.0] * len(cells)))
    slots = [None, slot([0, 1], [302.0, 304.0]), slot([2], [303.0]), slot([], [])]
    for name, t2m in (("bg.nc", 300.0), ("an.nc", 302.0)):
        with nc.Dataset(tmp_path / name, "w") as d:
            d.createDimension("Time", 1), d.createDimension("nCells", 3)
            for v, x in (("t2m", t2m), ("q2", 0.015), ("u10", 1.0), ("v10", 0.0)):
                d.createVariable(v, "f4", ("Time", "nCells"))[:] = x
    fit = runner._station_omb_oma(slots, tmp_path / "bg.nc", tmp_path / "an.nc")
    assert fit["T2m"]["n"] == 3 and fit["T2m"]["omb_mean"] == pytest.approx(3.0) and fit["T2m"]["oma_mean"] == pytest.approx(1.0)
    assert fit["u10"] == {"n": 0}
    assert runner.forecast_minus_inner_at_stations(slots)["t_mean"] == pytest.approx(0.5)
    assert runner._station_omb_oma([None, slot([], [])], tmp_path / "bg.nc", tmp_path / "an.nc") is None
    assert runner.forecast_minus_inner_at_stations([None]) is None
