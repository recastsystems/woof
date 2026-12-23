"""The station term fits the stations with the 2 m and 10 m values the analysis file holds, so an analysis does not fit
the stations worse than its background.

The file's t2m is the forecast's own t2m plus the inner model's Monin-Obukhov increment
(InnerPhysicsCompiledHrrrv5Model.write_surface_soil_to_nc).  Before 1.2.11 the station term compared each station
with the inner Monin-Obukhov value alone; on a stable night that value sat above the forecast's own, the solver cooled
the skin to fit stations it saw as colder, and the file's t2m ended colder than the forecast and the stations
(21 Dec 2026 04Z: mean O-B +0.38 K, O-A +1.18 K).  Here the inner model's 2 m temperature is the skin plus a known
offset, the forecast's own t2m is the skin, and the stations are 0.38 K warmer than the forecast: the solve runs the
real slot filling (runner.attach_forecast_station_values, from two history files), the real anchoring at the
background pass (all7_obs_operators_gpu.anchor_station_values, which both solvers call) and the real station term
(inner_physics_control_and_obs.eval_mo_surface_obs_and_cotangent), then writes t2m as the file does."""
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _READY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:   # no driver
    _READY = False
pytestmark = pytest.mark.skipif(not _READY, reason="needs CUDA")

N = 64              # cells, one station each
OFFSET = 1.2        # K: inner 2 m temperature minus the forecast's own, as on a stable night
OMB = 0.38          # K: stations minus the forecast's own t2m
SIGMA_T2M = 0.95    # the recipe's station error
SIGMA_SKIN = 2.3    # the recipe's skin background error


class _InnerModel:
    """Inner 2 m temperature = skin + OFFSET; q2, u10 and v10 = the forecast's.  The adjoint seeds the skin."""

    def __init__(self, q2, u10, v10):
        self.n_cells = N
        self.q2, self.u10, self.v10 = q2, u10, v10

    def diagnose_surface_2m10m(self, state):
        ts = state["tskin"][:N]
        return ts + np.float32(OFFSET), self.q2.copy(), self.u10.copy(), self.v10.copy(), {}

    def diagnose_surface_2m10m_adjoint(self, cache, a_t2m, a_q2m, a_u10, a_v10, cot):
        cot.setdefault("tskin", cp.zeros((N,), dtype=cp.float32))
        cot["tskin"][:N] += a_t2m


def _history(path: Path, t2m, q2, u10, v10):
    import netCDF4 as nc

    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("nCells", N)
        for name, val in (("t2m", t2m), ("q2", q2), ("u10", u10), ("v10", v10)):
            ds.createVariable(name, "f4", ("Time", "nCells"))[0, :] = val


def _station_slot():
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import DenseSurfaceObs

    rng = np.random.default_rng(7)
    t2m = (281.0 + 3.0 * rng.random(N)).astype(np.float32)
    q2 = np.full(N, 0.006, np.float32)
    u10 = rng.normal(0.0, 2.0, N).astype(np.float32)
    v10 = rng.normal(0.0, 2.0, N).astype(np.float32)
    ones = cp.ones((N,), dtype=cp.float32)
    slot = DenseSurfaceObs(
        cell_idx=cp.arange(N, dtype=cp.int32),
        t_obs=cp.asarray(t2m + np.float32(OMB)), qv_obs=cp.asarray(q2), u_obs=cp.asarray(u10), v_obs=cp.asarray(v10),
        valid_t=ones, valid_qv=ones, valid_uv=ones, n_obs=N, n_train_stations=N,
    )
    return slot, t2m, q2, u10, v10


def _solve(slot, model, ts_bg, *, anchored):
    """Minimise the station term plus the skin's background term in the skin, as the storm stage does, and return
    the inner 2 m temperature at the background and at the analysis."""
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import anchor_station_values
    from woof_rda.engines.fourdvar.inner_physics_control_and_obs import eval_mo_surface_obs_and_cotangent

    t2b = model.diagnose_surface_2m10m({"tskin": ts_bg})
    if anchored:
        assert anchor_station_values(slot, *t2b[:4])
    ts = ts_bg.copy()
    rate = np.float32(0.5 / (1.0 / SIGMA_T2M ** 2 + 1.0 / SIGMA_SKIN ** 2))
    for _ in range(200):
        cot = {}
        eval_mo_surface_obs_and_cotangent(model, {"tskin": ts}, cot, dense_sfc=slot, w_dense_sfc=1.0,
                                          sigma_t2m=SIGMA_T2M, huber_delta=50.0)
        grad = cot["tskin"][:N] + (ts - ts_bg) / np.float32(SIGMA_SKIN ** 2)
        ts = ts - rate * grad
    return t2b[0], model.diagnose_surface_2m10m({"tskin": ts})[0]


def _file_t2m(forecast_t2m, mo_bg, mo_an):
    # write_surface_soil_to_nc: the forecast's own t2m plus the inner increment, capped at 4 K
    return forecast_t2m + np.clip(cp.asnumpy(mo_an - mo_bg), -4.0, 4.0)


def test_the_slots_carry_the_forecasts_own_values_in_time_between_the_history_files(tmp_path):
    from woof_rda.engines.fourdvar.runner import attach_forecast_station_values

    slot, t2m, q2, u10, v10 = _station_slot()
    _history(tmp_path / "beg.nc", t2m, q2, u10, v10)
    _history(tmp_path / "end.nc", t2m + 1.0, q2 + 0.001, u10 - 1.0, v10 + 2.0)
    empty = None
    info = attach_forecast_station_values([empty, slot], tmp_path / "beg.nc", tmp_path / "end.nc", [0, 10], 15)
    assert info["forecast_values_at_stations"] is True
    np.testing.assert_allclose(cp.asnumpy(slot.bg_t_outer), t2m + 10.0 / 15.0, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(slot.bg_qv_outer), q2 + 0.001 * 10.0 / 15.0, atol=1e-7)
    np.testing.assert_allclose(cp.asnumpy(slot.bg_u_outer), u10 - 10.0 / 15.0, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(slot.bg_v_outer), v10 + 20.0 / 15.0, atol=1e-4)


def test_a_window_from_the_init_file_keeps_the_inner_comparison(tmp_path):
    import netCDF4 as nc

    from woof_rda.engines.fourdvar.runner import attach_forecast_station_values

    slot = _station_slot()[0]
    with nc.Dataset(str(tmp_path / "init.nc"), "w") as ds:
        ds.createDimension("nCells", N)
    info = attach_forecast_station_values([slot], tmp_path / "init.nc", tmp_path / "init.nc", [15], 15)
    assert info["forecast_values_at_stations"] is False and "t2m" in info["reason"]
    assert slot.bg_t_outer is None


def test_an_inner_2m_temperature_above_the_forecasts_own_does_not_make_the_analysis_fit_the_stations_worse(tmp_path):
    from woof_rda.engines.fourdvar.runner import attach_forecast_station_values

    slot, t2m, q2, u10, v10 = _station_slot()
    for name in ("beg.nc", "end.nc"):
        _history(tmp_path / name, t2m, q2, u10, v10)
    attach_forecast_station_values([slot], tmp_path / "beg.nc", tmp_path / "end.nc", [15], 15)
    model = _InnerModel(cp.asarray(q2), cp.asarray(u10), cp.asarray(v10))
    ts_bg = cp.asarray(t2m)                       # the forecast's own t2m is the skin; the inner value is OFFSET above
    obs = cp.asnumpy(slot.t_obs)

    mo_bg, mo_an = _solve(slot, model, ts_bg, anchored=True)
    oma = float(np.mean(obs - _file_t2m(t2m, mo_bg, mo_an)))
    assert abs(oma) < 0.5 * OMB, f"O-A {oma:+.3f} K against O-B {OMB:+.2f} K"
    assert float(cp.mean(mo_an - mo_bg)) > 0.0, "stations warmer than the forecast warm the analysis"

    # the comparison the station term made before 1.2.11, for the record: the same solve against the inner value alone
    plain, *_ = _station_slot()
    mo_bg0, mo_an0 = _solve(plain, model, ts_bg, anchored=False)
    oma0 = float(np.mean(obs - _file_t2m(t2m, mo_bg0, mo_an0)))
    assert oma0 > OMB, f"against the inner value alone O-A is {oma0:+.3f} K, O-B {OMB:+.2f} K"
