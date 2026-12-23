"""Airports and other station networks: a volunteer network's own bias comes off its reports, the weather stays, and a station counts once."""
import sys, types
from types import SimpleNamespace

import numpy as np
import pytest

from woof_rda.engines.fourdvar.station_networks import (AIRPORT, network_name, network_offsets, station_network_settings,
                                                        treat_station_networks)


@pytest.fixture(autouse=True)
def _host_arrays(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype)))


def _window(bias_q=0.0009, bias_t=0.4, seed=3):
    """Two slots over 300 km: 40 airports reporting once a slot, 120 volunteers four times; weather that varies in space."""
    r = np.random.default_rng(seed)
    lat, lon = r.uniform(27, 30, 160), r.uniform(-83, -80, 160)
    geom = SimpleNamespace(lat_deg=lat, lon_deg=lon)
    air = np.arange(160) < 40
    weather = 1.5e-3 + 1.0e-3 * np.sin(np.radians(60 * (lat - 27)))
    slots = []
    for _ in range(2):
        i = np.concatenate([np.flatnonzero(air), np.repeat(np.flatnonzero(~air), 4)])
        n = len(i)
        bg_t, bg_q = np.full(n, 303.0), np.full(n, 0.016)
        slots.append(SimpleNamespace(
            cell_idx=i.astype(np.int32), n_obs=n, station=np.array([f"S{k}" for k in i]),
            network=np.where(air[i], AIRPORT, "APRSWXNET"), bg_t_outer=bg_t, bg_qv_outer=bg_q,
            t_obs=(bg_t + 0.5 + bias_t * ~air[i] + r.normal(0, 0.1, n)).astype(np.float32),
            qv_obs=(bg_q + weather[i] + bias_q * ~air[i] + r.normal(0, 1e-4, n)).astype(np.float32),
            valid_t=np.ones(n, np.float32), valid_qv=np.ones(n, np.float32), valid_uv=np.ones(n, np.float32)))
    return slots, geom, weather


def test_names():
    assert [network_name(x) for x in ("", "MADIS_METAR", "MADIS_HFMETAR", "MADIS_APRSWXNET", "MesoWest")] == [
        AIRPORT, AIRPORT, AIRPORT, "APRSWXNET", "MESOWEST"]


def test_absent_block_changes_nothing():
    slots, geom, _ = _window()
    before = [s.qv_obs.copy() for s in slots]
    assert station_network_settings({}) is None
    assert treat_station_networks(slots, geom, None) == {"asked": False}
    assert all(np.array_equal(a, s.qv_obs) for a, s in zip(before, slots)) and all(s.valid_t.min() == 1.0 for s in slots)


def test_network_bias_comes_off_and_the_weather_stays():
    slots, geom, weather = _window()
    before = [(s.t_obs.copy(), s.qv_obs.copy()) for s in slots]
    info = treat_station_networks(slots, geom, station_network_settings({"station_networks": {"correct": "window"}}))
    assert info["offsets"]["qv"]["APRSWXNET"]["offset"] == pytest.approx(0.0009, abs=1e-4)
    assert info["offsets"]["t"]["APRSWXNET"]["offset"] == pytest.approx(0.4, abs=0.05)
    for (t0, q0), s in zip(before, slots):
        a = s.network == AIRPORT
        assert np.array_equal(q0[a], s.qv_obs[a]) and np.array_equal(t0[a], s.t_obs[a])
        assert np.abs((s.qv_obs - 0.016 - weather[s.cell_idx])[~a]).mean() < 2.0e-4


def test_other_networks_with_a_larger_error():
    slots, geom, _ = _window()
    info = treat_station_networks(slots, geom, station_network_settings({"station_networks": {"error_factor": 2.0}}))
    assert info["weight"]["valid_qv"]["airports"] == pytest.approx(80.0, rel=1e-4)
    assert info["weight"]["valid_qv"]["others"] == pytest.approx(2 * 480.0 / 4, rel=1e-4)


def test_a_window_without_forecast_values_says_so():
    slots, geom, _ = _window()
    slots[0].bg_t_outer = None
    before = slots[1].qv_obs.copy()
    info = treat_station_networks(slots, geom, station_network_settings({"station_networks": {"correct": "window"}}))
    assert "missing" in info["not_corrected"] and np.array_equal(before, slots[1].qv_obs)


def test_few_stations_are_left_as_they_are():
    n = np.array([AIRPORT] * 5 + ["RAWS"] * 3)
    off = network_offsets(np.array(list("abcdefgh")), n, np.zeros((8, 3)), np.r_[np.zeros(5), np.ones(3)], radius_km=60, min_stations=10, limit=6)
    assert off == {}


@pytest.mark.parametrize("bad", [{"corect": "window"}, {"correct": "always"}, {"error_factor": 0.5}])
def test_wrong_keys_are_refused(bad):
    with pytest.raises(ValueError, match="station_networks"):
        station_network_settings({"station_networks": bad})


def test_a_stations_own_offset_from_the_table(tmp_path):
    slots, geom, _ = _window()
    f = tmp_path / "station_offsets_x.csv"
    f.write_text("# taken from ten days\nstation,hour_utc,dt_k,dqv_kgkg\nS100,22,1.0,0.002\nS100,2,3.0,0.004\nS5,0,9,9\n")
    before = [s.t_obs.copy() for s in slots]
    info = treat_station_networks(slots, geom, station_network_settings({"station_networks": {"correct": "table"}}),
                                  t0_epoch=86400.0 * 20000, table_files=[f])          # midnight: half way from 22 to 02
    off = info["offsets"]["t"]["APRSWXNET"]["offset"]
    for t0, s in zip(before, slots):
        d = t0 - s.t_obs
        assert np.allclose(d[s.station == "S100"], 2.0, atol=1e-3)
        assert np.allclose(d[(s.network != AIRPORT) & (s.station != "S100")], off, atol=1e-3)
        assert np.allclose(d[s.network == AIRPORT], 0.0)                               # an airport keeps its report, table or not
    assert info["table"]["stations_found"] == 1
    with pytest.raises(ValueError, match="station_offsets"):
        treat_station_networks(slots, geom, station_network_settings({"station_networks": {"correct": "table"}}), t0_epoch=0.0)


def test_heights_and_networks_come_along_from_the_files(tmp_path):
    from woof_rda.engines.fourdvar.runner import SURFACE_DENSE_KEYS, _merge_point_files

    row = lambda name, **k: {**{c: np.zeros(1) for c in SURFACE_DENSE_KEYS}, "station": np.array([name]), **k}
    np.savez(tmp_path / "surface_dense_a.npz", **row("KAAA"))
    np.savez(tmp_path / "surface_dense_b.npz", **row("KAAA"))                         # the same report in a second file
    np.savez(tmp_path / "surface_dense_c.npz", **row("C1", source_net=np.array(["MADIS_APRSWXNET"]), elev_m=np.array([1200.0])))
    d = _merge_point_files(sorted(tmp_path.glob("*.npz")), SURFACE_DENSE_KEYS, optional={"source_net": "", "elev_m": float("nan")})
    assert d["station"].tolist() == ["KAAA", "C1"] and d["source_net"].tolist() == ["", "MADIS_APRSWXNET"]
    assert np.isnan(d["elev_m"][0]) and d["elev_m"][1] == 1200.0


def _add(slots, name, n, q, cells):
    """n stations of the network `name` in every slot, their vapour q above the background."""
    for s in slots:
        for k, v in dict(cell_idx=np.array(cells, np.int32), station=np.array([f"{name}{i}" for i in range(n)]), network=np.full(n, name),
                         bg_t_outer=np.full(n, 303.0), bg_qv_outer=np.full(n, 0.016), t_obs=np.full(n, 303.0, np.float32),
                         qv_obs=np.full(n, 0.016 + q, np.float32), **{w: np.ones(n, np.float32) for w in ("valid_t", "valid_qv", "valid_uv")}).items():
            setattr(s, k, np.concatenate([getattr(s, k), v]))
        s.n_obs += n


@pytest.mark.parametrize("n", [4, 15])
def test_a_network_named_never_correct_stays_and_moves_nobody_else(n, tmp_path):
    """With and without the named network in the file, the other networks' offsets are the same, also those of the small ones."""
    (tmp_path / "station_offsets_a.csv").write_text("station,hour_utc,dt_k,dqv_kgkg\nPIER0,12,1.0,0.002\n")
    got = []
    for extra in (False, True):
        slots, geom, _ = _window()
        _add(slots, "FARM", 6, 0.0010, range(40, 46)), _add(slots, "ROAD", 6, 0.0020, range(50, 56))    # small ones: together 12
        if extra:
            _add(slots, "PIER", n, 0.0050, range(60, 60 + n))
        st = station_network_settings({"station_networks": {"correct": "table", "never_correct": ["Pier"], "error_factor": 2.0}})
        info = treat_station_networks(slots, geom, st, t0_epoch=12 * 3600.0, table_files=[tmp_path / "station_offsets_a.csv"])
        got.append({k: dict(v) for k, v in info["offsets"].items()})
        if extra:
            for s in slots:
                m = s.network == "PIER"
                assert np.allclose(s.qv_obs[m], 0.021) and np.all(s.valid_qv[m] == 1.0) and np.allclose(s.valid_qv[s.network == "FARM"], 0.25)
    assert got[0] == got[1] and set(got[0]["qv"]) == {"APRSWXNET", "FARM", "ROAD"}


def test_few_airports_leave_the_network_as_it_is():
    slots, geom, _ = _window()
    for s in slots:                                                     # only 6 of the 40 airports report
        keep = (s.network != AIRPORT) | (s.cell_idx < 6)
        for k in ("cell_idx", "station", "network", "bg_t_outer", "bg_qv_outer", "t_obs", "qv_obs", "valid_t", "valid_qv", "valid_uv"):
            setattr(s, k, getattr(s, k)[keep])
        s.n_obs = int(keep.sum())
    before = [s.qv_obs.copy() for s in slots]
    info = treat_station_networks(slots, geom, station_network_settings({"station_networks": {"correct": "window"}}))
    assert info["offsets"]["qv"]["APRSWXNET"]["offset"] is None and info["offsets"]["qv"]["APRSWXNET"]["airports"] <= 6
    assert all(np.array_equal(a, s.qv_obs) for a, s in zip(before, slots))
    treat_station_networks(slots, geom, station_network_settings({"station_networks": {"correct": "window", "min_airports": 1}}))
    assert not np.array_equal(before[0], slots[0].qv_obs)


@pytest.mark.parametrize("block", [True, "window", {"never_correct": "PIER"}, {"never_correct": [3]}, {"min_airports": 0}])
def test_a_block_of_the_wrong_form_is_refused(block):
    with pytest.raises(ValueError, match="station_networks"):
        station_network_settings({"station_networks": block})
