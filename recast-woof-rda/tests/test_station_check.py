"""Broken sensors go, storms and dry lines stay. Processor only: python -m pytest test_station_check.py"""
import sys, types
from types import SimpleNamespace as NS
import numpy as np, pytest
from woof_rda.engines.fourdvar.station_check import check_station_reports
@pytest.fixture(autouse=True)
def _host_arrays(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype)))
def window(n=60, slots=2, spread_deg=2.0):
    r = np.random.default_rng(0); la, lo = 35 + r.uniform(-spread_deg, spread_deg, n), -90 + r.uniform(-spread_deg, spread_deg, n); S = []
    for _ in range(slots):
        o = lambda x, s: (x + r.normal(0, s, n)).astype(np.float32); one = lambda: np.full(n, 1 / slots, np.float32)
        S.append(NS(n_obs=n, station=np.array([f"K{i:03d}" for i in range(n)]), cell_idx=np.arange(n), bg_t_outer=np.full(n, 303.), bg_qv_outer=np.full(n, .016), bg_u_outer=np.zeros(n), bg_v_outer=np.zeros(n),
                    t_obs=o(303, 1), qv_obs=o(.016, .001), u_obs=o(0, 2), v_obs=o(0, 2), valid_t=one(), valid_qv=one(), valid_uv=one()))
    return S, NS(lat_deg=la, lon_deg=lo)
total = lambda S, k, i: sum(float(getattr(s, k)[i]) for s in S)
def test_good_reports_stay():
    S, g = window(); i = check_station_reports(S, g); assert all(i[k]["reports_left_out"] == 0 for k in ("temperature", "dew_point", "wind")) and total(S, "valid_t", 5) == 1
@pytest.mark.parametrize("key,to,label", [("t_obs", 303 - 35, "temperature"), ("qv_obs", 2e-4, "dew_point"), ("qv_obs", .031, "dew_point"), ("u_obs", 30., "wind")])
def test_a_broken_sensor_goes(key, to, label):
    S, g = window()
    for s in S: getattr(s, key)[7] = to
    i = check_station_reports(S, g); assert i[label]["stations"] == ["K007"]; k = {"temperature": "valid_t", "dew_point": "valid_qv", "wind": "valid_uv"}[label]
    assert total(S, k, 7) == 0 and total(S, k, 8) == 1 and (label != "temperature" or total(S, "valid_qv", 7) == 0)
def test_one_garbled_report_goes_and_the_station_still_counts_once():
    S, g = window(); S[0].t_obs[7] = 250.; check_station_reports(S, g); assert S[0].valid_t[7] == 0 and S[1].valid_t[7] == pytest.approx(1)
def test_a_cold_pool_at_one_station_and_a_dry_line_stay():
    S, g = window(); west = g.lon_deg < -90.8
    for s in S: s.t_obs[7] -= 13; s.v_obs[7] += 18; s.qv_obs[west] = .0045                       # dew point 1 C against 21 C
    i = check_station_reports(S, g); assert all(i[k]["reports_left_out"] == 0 for k in ("temperature", "dew_point", "wind"))
def test_a_forecast_that_is_wrong_everywhere_costs_no_report():
    S, g = window()
    for s in S: s.bg_t_outer += 20
    assert check_station_reports(S, g)["temperature"]["reports_left_out"] == 0
def test_a_window_without_forecast_values_is_left_alone():
    S, g = window(); S[0].bg_t_outer = None; assert check_station_reports(S, g) == {"checked": False} and total(S, "valid_t", 3) == 1
def test_a_wind_from_direction_zero_with_a_speed_has_no_direction():
    """KOWB 15 Mar 2025 17:56Z, '00035KT' among south winds, was read as 18 m/s from the north."""
    from woof_rda.obs import build_cycle_obs as b
    row = lambda d, k: b.station_row("KOWB", 37.7, -87.2, 124., 0., 290., 285., d, k, 29.5)
    assert np.isnan(row(0., 35.)["v"]) and row(0., 0.)["v"] == 0 and row(360., 10.)["v"] == pytest.approx(-5.144, abs=.01) and row(0., 35.)["tk"] == 290.
