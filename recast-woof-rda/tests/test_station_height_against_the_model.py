"""A station on a ridge or in a canyon the mesh does not have is left out: it measures air its model cell does not hold.

Western US at HRRR's 3 km, 21 Dec 2026 22Z and 15 Jul 2026 21Z: 34 of 365 and 31 of 363 stations stood more than 100 m
from the model's ground (529 m at most); their 2 m temperature was 2.08 and 3.87 K off the model where the others were
1.2 and 1.5, against a station error of 0.95 K in the solve, and their wind 7.0 m/s where the others were 3.4."""
import datetime as dt
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np

T0 = dt.datetime(2026, 12, 21, 22, 0, tzinfo=dt.timezone.utc)


def test_the_solve_leaves_out_stations_far_from_the_models_ground(tmp_path, monkeypatch):
    from scipy.spatial import cKDTree

    import woof_rda.engines.fourdvar.all7_obs_operators_gpu   # noqa: F401  with the real cupy, before the stand-in
    from woof_rda.engines.fourdvar import runner
    from woof_rda.obs.radar_3d_obs_builder import write_obs_group_nc4

    ground = np.array([1500.0, 1500.0, 1500.0, 1500.0])
    height = np.array([1560.0, 1610.0, 1390.0, 1500.0], "f4")          # 60 m off, 110 above, 110 below, level
    lat, lon = np.array([39.0, 39.5, 40.0, 40.5]), np.full(4, -117.0)
    ones = np.ones(4, "f4")
    write_obs_group_nc4(
        tmp_path / "surface_obs_20261221_2200Z.nc4",
        {"latitude": (lat.astype("f4"), ""), "longitude": (lon.astype("f4"), ""), "stationElevation": (height, "m"),
         "dateTime": (np.full(4, int(T0.timestamp()) - 60), "seconds since 1970-01-01T00:00:00Z"),
         "stationIdentification": (np.array(["KA", "KB", "KC", "KD"], dtype=object), "")},
        {"airTemperature": (280 * ones, ones, "K"), "specificHumidity": (0.004 * ones, ones, "kg kg-1"),
         "windEastward": (ones, ones, "m s-1"), "windNorthward": (ones, ones, "m s-1")},
    )
    mid = ground[:, None] + np.array([[10.0, 30.0]])
    geom = NS(lat_deg=lat, lon_deg=lon, nCells=4, nVert=2, z_mid_np=mid, z_agl_np=mid - ground[:, None],
              bdyWeight=NS(get=lambda: ones))
    cos_ref = np.cos(np.radians(lat.mean()))
    fake = NS(asarray=lambda a, *k, **kw: np.asarray(a), float32=np.float32, int32=np.int32)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    t0 = T0.timestamp()
    aux = runner._load_optional_aux_obs(
        tmp_path / "none", geom, cKDTree(np.c_[lat, lon * cos_ref]), t0 - 900, T0, [t0], {}, 1.0, 1.0,
        station_dirs=[tmp_path],
    )
    slot = aux["sfc_slots"][0]
    assert sorted(np.asarray(slot.cell_idx).tolist()) == [0, 3]
    assert aux["sfc_info"]["stations_used"] == 2 and aux["sfc_info"]["stations_off_the_model_ground"] == 2


def test_the_heights_of_surface_dense_files_are_read_too(tmp_path, monkeypatch):
    """Files of the surface_dense kind carry elev_m; until 1.2.11 the check never saw it and used every station."""
    from woof_rda.engines.fourdvar import runner

    ground, height = 1500.0, np.array([1560.0, 1610.0, 1390.0, np.nan])       # 60 m off, 110 above, 110 below, not given
    lat, n = np.array([39.0, 39.5, 40.0, 40.5]), 4
    np.savez(tmp_path / "surface_dense_a.npz", station=np.array(["KA", "KB", "KC", "KD"]), epoch=np.full(n, T0.timestamp()), lat=lat,
             lon=np.full(n, -117.0), elev_m=height, split_withheld=np.zeros(n, "i1"), T2m_k=np.full(n, 280.0), qv2m=np.full(n, 0.004),
             u10=np.ones(n), v10=np.ones(n))
    np.savez(tmp_path / "surface_dense_b.npz", station=np.array(["KE"]), epoch=np.full(1, T0.timestamp()), lat=lat[:1], lon=np.full(1, -117.0),
             split_withheld=np.zeros(1, "i1"), T2m_k=np.full(1, 281.0), qv2m=np.full(1, 0.004), u10=np.ones(1), v10=np.ones(1))
    fast, ops = ModuleType("fast"), ModuleType("ops")
    fast.build_obs_interp3d = None
    fast.station_on_model_ground = lambda elev, geom, cells: ~(np.abs(np.asarray(elev, "f8") - ground) > 100.0)
    fast.station_cells = lambda geom, tree, lats, lons, cos_ref, networks=None: tree.query(np.column_stack([np.asarray(lats), np.asarray(lons) * cos_ref]), k=1)
    for name in ("DenseSurfaceObs", "GoesGlmSlotObs", "UpperAir3DObs"):
        setattr(ops, name, lambda **kw: NS(**kw))
    monkeypatch.setitem(sys.modules, "cupy", NS(asarray=lambda a, *k, **kw: np.asarray(a), float32=np.float32, int32=np.int32))
    monkeypatch.setitem(sys.modules, "woof_rda.engines.fast.multi_radar_obs_gpu", fast)
    monkeypatch.setitem(sys.modules, "woof_rda.engines.fourdvar.all7_obs_operators_gpu", ops)
    tree = NS(query=lambda pts, k=1: (np.zeros(len(pts)), np.round((np.asarray(pts)[:, 0] - 39.0) * 2).astype(np.int64)))
    t0 = T0.timestamp()
    aux = runner._load_optional_aux_obs(tmp_path, NS(lat_deg=lat, bdyWeight=NS(get=lambda: np.ones(4))), tree, t0 - 900, T0, [t0], {}, 1.0, 1.0)
    assert sorted(np.asarray(aux["sfc_slots"][0].cell_idx).tolist()) == [0, 0, 3]                 # KA, KE and KD
    assert aux["sfc_info"]["stations_off_the_model_ground"] == 2
