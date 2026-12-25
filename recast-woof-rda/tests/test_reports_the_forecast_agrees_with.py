"""A radar report the forecast agrees with asks the search for no change, though its operator reads light rain too weak.

Breakage prevented: on 21 May 2024 in Iowa a forecast fitted to its own echo got 2.09 Tg of rain nobody saw."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fast import tempo_refl_gpu as T  # noqa: E402
from woof_rda.engines.fourdvar import obs_and_b_gpu as O  # noqa: E402


def _slot(z, column):
    z = np.asarray(z, "f4")
    return NS(z_obs=z, is_clear_air=np.zeros(len(z), bool), interp=NS(nObs=len(z), fwd=lambda f: f[column, np.arange(len(z))]))


@pytest.fixture()
def echoes(monkeypatch):
    """Two files: the forecast's own echo and what the operator reads of it."""
    monkeypatch.setattr(O, "cp", NS(asnumpy=np.asarray, asarray=np.asarray, float32=np.float32))
    own = np.array([[24.0, 24.0, 24.0, 24.0, 3.0, 45.0]], "f4")
    read = np.array([[18.0, 18.0, 18.0, 18.0, 2.0, 45.0]], "f4")
    asked = []
    monkeypatch.setattr(O, "echo_of_file", lambda path, kinds: asked.append((path, kinds)) or ((own, read) if path == "start" else (own, read + 1.0)))
    return asked


def test_a_report_that_agrees_moves_by_the_operators_error(echoes):
    z = [24.0, 27.0, 24.0 + 6.4, 40.0, 24.0, 45.0]                       # agrees, agrees within 3.2, half way, differs, no forecast echo, right already
    slots = [_slot(z, 0), None, None, _slot(z, 0)]
    out = O.read_reports_as_the_operator_does(slots, (0, 5, 10, 15), 15, ("start", "end"), ("a", "b"))
    np.testing.assert_allclose(slots[0].z_target, [18.0, 21.0, 24.0 + 6.4 - 3.0, 40.0, 24.0, 45.0], atol=1e-5)
    np.testing.assert_allclose(slots[3].z_target[:2], [19.0, 22.0], atol=1e-5)                      # the end of the window has its own file
    np.testing.assert_allclose(slots[0].z_obs, z, atol=1e-5)
    assert echoes == [("start", "a"), ("end", "b")] and out["reports_of_echo"] == 12 and out["reports_moved"] == 6 + 1
    assert O.read_reports_as_the_operator_does([_slot(z, 0)], (0,), 15, ("start", "end"), None)["reports_moved"] == 0


def _card():
    import cupy as cp
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception as exc:
        pytest.skip(f"no CUDA device ({exc})")
    return cp


def test_a_right_forecast_of_light_rain_is_left_alone_on_a_card(tmp_path):
    """Few large drops at 0.03 g/kg: 25 dBZ. The operator reads 7 dB less; the cost and its slope are zero all the same."""
    cp = _card()
    import netCDF4 as nc
    from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D

    n, nz = 40, 4
    path = tmp_path / "forecast.nc"
    rho, th = 1.0, 300.0
    q = np.full((n, nz), 3.0e-5)
    f = dict(qr=q, nr=q * (3672.0 / 2.0) ** 3 / (np.pi * 1000.0), qg=0 * q, ng=0 * q, volg=0 * q, qs=0 * q, qc=0 * q, qv=0 * q + 0.01, rho=0 * q + rho, theta=0 * q + th)
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1); ds.createDimension("nCells", n); ds.createDimension("nVertLevels", nz)
        for k, a in f.items():
            ds.createVariable(k, "f8", ("Time", "nCells", "nVertLevels"))[0] = a
    kinds = T.particle_kinds_of_files(path, path)
    own, read = O.echo_of_file(path, kinds[0])
    assert own.mean() > 20.0 and (own - read).mean() > 4.0, (own.mean(), read.mean())
    ci, one = cp.arange(n, dtype="i"), cp.ones(n, dtype="f")
    slot = NS(is_clear_air=ci < 0, z_obs=cp.asarray(own[:, 1]), weight=one, inv_sigma=one / np.float32(3.2),
              interp=GpuObsInterp3D(n, nz, ci, ci, ci, one, one * 0, one * 0, ci * 0 + 1, ci * 0 + 2, one, one * 0))
    model = NS(n_cells=n, n_edges=n, nz=nz, n_edges_pad=n + 1, zz_d=cp.ones((nz, n), "f"))
    state = {k: cp.full((nz, n + 1), v, "f") for k, v in (("rho", rho), ("rho_theta", rho * th * (1.0 + 461.6 / 287.0 * 0.01)), ("rho_u", 0.0))}
    state["rho_w"] = cp.zeros((nz + 1, n + 1), "f")
    state["scalars"] = cp.zeros((8, nz, n + 1), "f")
    state["scalars"][0], state["scalars"][2] = np.float32(0.01), np.float32(3.0e-5)
    args = dict(zip(("n0r_cnz", "n0g_cnz", "rhog_cnz", "hail_cnz"), (cp.asarray(np.ascontiguousarray(a), "f") for a in kinds[0])))
    cost = lambda: O.eval_prog_state_obs_and_cotangent(model, state, z_slot=slot, vr_slot=None, rh_slot=None, asos_slot=None, w_z=1.0, **args)
    before, slope = cost()
    assert before["Jo_nexrad_z"] > 20.0 and float(abs(slope["scalars"][2]).max()) > 0.0       # what asked for more rain
    O.read_reports_as_the_operator_does([slot], (0,), 15, (path, path), kinds)
    after, slope = cost()
    assert after["Jo_nexrad_z"] < 1.0e-6 * before["Jo_nexrad_z"]
