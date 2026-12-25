"""Reports the melting snow has made too strong are left out while they ask for more water (experimental, off by default)."""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("cupy")
import netCDF4 as nc  # noqa: E402

from woof_rda.engines.fourdvar import obs_and_b_gpu as O  # noqa: E402

NZ = 40
HIGH = (np.arange(NZ) + 0.5) * 250.0                # m
FREEZE = 3000.0
WARM = 273.15 - 0.0065 * (HIGH - FREEZE)


def _forecast(path, n):
    p = 1.0e5 * np.exp(-HIGH / 8000.0)
    rho = p / (287.0 * WARM)                         # dry air
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", 1); ds.createDimension("nCells", n); ds.createDimension("nVertLevels", NZ)
        for k, a in (("theta", WARM * (1.0e5 / p) ** (287.0 / 1004.5)), ("qv", 0.0 * p), ("rho", rho)):
            ds.createVariable(k, "f8", ("Time", "nCells", "nVertLevels"))[0] = np.tile(a, (n, 1))
    return path


def _reports(column_dbz, no_echo=()):
    """One report on every level of each column (a column: its strongest echo 1.5 km above 0 C and higher, else 25 dBZ)."""
    n = len(column_dbz)
    cell, lev = np.repeat(np.arange(n), NZ), np.tile(np.arange(NZ), n)
    z = np.where(HIGH[lev] >= FREEZE + 1500.0, np.asarray(column_dbz)[cell], 25.0).astype("f4")
    return cell, lev, z


@pytest.fixture()
def host(monkeypatch):
    monkeypatch.setattr(O, "cp", NS(asnumpy=np.asarray, asarray=np.asarray, float32=np.float32))


def test_the_layer_and_the_columns_of_the_rule(host, tmp_path):
    cell, lev, z = _reports([20.0, 45.0, 2.0])       # layered rain, a storm's core, nothing above
    slot = NS(z_obs=z, is_clear_air=(lev == 11) & (cell == 0), interp=NS(nObs=len(z), c0=cell, fwd=lambda f: f[cell, lev]))
    f = _forecast(tmp_path / "f.nc", 3)
    out = O.mark_bright_band([slot, None], (0, 5), 15, (f, f), NS(z_mid_np=np.tile(HIGH, (3, 1))))
    marked = HIGH[lev[slot.in_band]]
    assert set(cell[slot.in_band]) == {0} and marked.min() >= FREEZE - 800.0 and marked.max() <= FREEZE + 400.0
    assert len(marked) == 4 == out["reports_in_the_band"]          # 2375, 2625, 3125, 3375 m; the no-echo report at 2875 m stays


def test_off_by_default():
    here = Path(O.__file__).parent
    for name in ("runner.py", "distributed_4dvar.py"):
        assert 'if bool(o_cfg.get("leave_out_bright_band", False)):' in (here / name).read_text()
    assert "leave_out_bright_band" not in "".join(p.read_text() for p in (here.parent.parent / "configs").glob("4dvar*.yaml"))


def test_one_column_on_a_card(tmp_path):
    """The start is right and the reports are its own echo with 8 dB of band: without the rule the cost asks for water, with
    it nothing; reports weaker than the forecast in the same layer still take water away."""
    import cupy as cp
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception as exc:
        pytest.skip(f"no CUDA device ({exc})")
    from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D

    rain, snow = np.where(HIGH < FREEZE, 2.0e-4, 0.0), np.where(HIGH >= FREEZE - 500.0, 4.0e-4 * np.exp(-(HIGH - FREEZE) / 3000.0), 0.0)
    rho = 1.0e5 * np.exp(-HIGH / 8000.0) / (287.0 * WARM)
    th = WARM * (1.0e5 / (rho * 287.0 * WARM)) ** (287.0 / 1004.5)
    model = NS(n_cells=1, n_edges=1, nz=NZ, n_edges_pad=2, zz_d=cp.ones((NZ, 1), "f"))
    col = lambda a: cp.asarray(np.tile(np.asarray(a, "f4")[:, None], (1, 2)))
    state = {"rho": col(rho), "rho_theta": col(rho * th), "rho_u": cp.zeros((NZ, 2), "f"), "rho_w": cp.zeros((NZ + 1, 2), "f"), "scalars": cp.zeros((8, NZ, 2), "f")}
    state["scalars"][2], state["scalars"][4] = col(rain), col(snow)
    lev, zero, one = cp.arange(NZ, dtype="i"), cp.zeros(NZ, "i"), cp.ones(NZ, "f")
    a = cp.ones((1, NZ), "f")
    seen = {}

    def cost(z, band=None):
        slot = NS(is_clear_air=zero > 0, z_obs=cp.asarray(np.asarray(z, "f4")), weight=one, inv_sigma=one / np.float32(3.2),
                  interp=GpuObsInterp3D(NZ, NZ, zero, zero, zero, one, one * 0, one * 0, lev, cp.minimum(lev + 1, NZ - 1), one, one * 0))
        if band is not None:
            O.mark_bright_band([slot], (0,), 15, (_forecast(tmp_path / "f.nc", 1),) * 2, NS(z_mid_np=HIGH[None, :]))
        c, g = O.eval_prog_state_obs_and_cotangent(model, state, z_slot=slot, vr_slot=None, rh_slot=None, asos_slot=None, n0r_cnz=a * 8e6,
                                                   n0g_cnz=a * 4e6, rhog_cnz=a * 400, w_z=1.0)
        seen["g"] = cp.asnumpy(g["scalars"][:, :, 0])
        return c["Jo_nexrad_z"]

    # the start's own echo, read back from the cost's own kernel
    rt = lambda q, e: cp.asarray(np.sqrt(np.asarray(q, "f4") + e)[None, :], "f")
    own = cp.asnumpy(O.tempo_refl_fwd_adj_s(rt(rain, O.Q_EPS_R), rt(snow, O.Q_EPS_S), rt(0 * rain, O.Q_EPS_G), cp.asarray(rho[None, :], "f"),
                                            cp.asarray(WARM[None, :], "f"), a * 8e6, a * 4e6, a * 400, None, z_floor=1.0)[0])[0]
    layer = (HIGH >= FREEZE - 800.0) & (HIGH <= FREEZE + 400.0)
    print("own echo", own.round(1).tolist())
    asks = cost(own + 8.0 * layer)
    assert asks > 1.0 and seen["g"][[2, 4]].min() < 0.0
    assert cost(own + 8.0 * layer, band=True) < 1.0e-3 * asks
    takes = cost(own - 5.0 * layer)
    assert takes > 1.0 and cost(own - 5.0 * layer, band=True) == pytest.approx(takes, rel=1e-6)
