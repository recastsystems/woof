"""An analysis file's surface pressure is that of its own column (it stayed the forecast's up to 1.2.11). No card needed."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cupy")
nc = pytest.importorskip("netCDF4")
prep = pytest.importorskip("woof.hex.cuda_physics_prep_v841")
from woof_rda.engines.surface_pressure import CP, G, P0, RD, RV, write_surface_pressure  # noqa: E402

N, NZ = 7, 4
Z = np.linspace(0.0, 900.0, N)[:, None] + np.array([0.0, 20.0, 65.0, 140.0, 260.0])


def _file(path, dtheta=0.0, old=99999.0):
    zm = 0.5 * (Z[:, 1:] + Z[:, :-1])
    with nc.Dataset(str(path), "w") as ds:
        for d, m in (("Time", 1), ("nCells", N), ("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1)):
            ds.createDimension(d, m)
        ds.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = Z
        put = lambda k, v: ds.createVariable(k, "f4", ("Time", "nCells", "nVertLevels")).__setitem__(0, v)
        put("theta", 300.0 + 4e-3 * zm + dtheta)
        put("rho", 1.16 * np.exp(-zm / 9500.0))
        put("qv", 0.014 * np.exp(-zm / 2500.0))
        ds.createVariable("surface_pressure", "f4", ("Time", "nCells"))[0] = old
    return nc.Dataset(str(path), "r+")


def test_it_is_the_engines_own_sum(tmp_path):
    with _file(tmp_path / "a.nc") as ds:
        write_surface_pressure(ds)
        got = np.asarray(ds["surface_pressure"][0], "f8")
        rho, q, th = (np.asarray(ds[k][0], "f8") for k in ("rho", "qv", "theta"))
    p = P0 * (RD * rho[:, 0] * th[:, 0] * (1 + RV / RD * q[:, 0]) / P0) ** (CP / (CP - RD))
    t1, t2 = Z[:, 1] - Z[:, 0], Z[:, 2] - Z[:, 1]
    r1, r2 = rho[:, 0] * (1 + q[:, 0]), rho[:, 1] * (1 + q[:, 1])
    assert float(prep.GRAVITY_F32) == pytest.approx(G, abs=1e-6)
    np.testing.assert_allclose(got, p + 0.5 * G * t1 * (r1 - 0.5 * (r2 - r1) * t1 / (t1 + t2)), atol=0.02)
    # the ground lies half a layer under the lowest level: 10 m of this air
    np.testing.assert_allclose(got - p, G * 10.0 * r1, rtol=0.01)


def test_a_warmer_column_of_the_same_mass_has_the_higher_pressure(tmp_path):
    with _file(tmp_path / "a.nc") as a, _file(tmp_path / "b.nc", dtheta=1.0) as b:
        write_surface_pressure(a), write_surface_pressure(b)
        d = np.asarray(b["surface_pressure"][0], "f8") - np.asarray(a["surface_pressure"][0], "f8")
    assert (d > 400.0).all() and (d < 520.0).all()          # 1.4 p dtheta / theta


@pytest.mark.parametrize("mode", ["incremental", "direct"])
def test_both_ways_of_writing_end_with_it(tmp_path, monkeypatch, mode):
    from woof_rda.engines.fourdvar import analysis_writer as unit

    _file(tmp_path / "bg.nc").close()

    class Model:
        def write_incremental_analysis_to_nc(self, opt, bg, init, end, out, stamp, update_diagnostics):
            _file(out, dtheta=1.0).close()
            return {}

    monkeypatch.setattr(unit, "write_trajectory_endpoint_to_init_nc", lambda m, e, t, out, s: _file(out, dtheta=1.0).close() or {})
    unit.write_analysis(Model(), {}, {}, init_nc=tmp_path / "bg.nc", bg_end_nc=tmp_path / "bg.nc", out_nc=tmp_path / "an.nc",
                        stamp="s", write_mode=mode, use_mo_surface=False, update_surface_diags=False)
    with nc.Dataset(str(tmp_path / "an.nc"), "r+") as ds:
        got = np.asarray(ds["surface_pressure"][0]).copy()
        write_surface_pressure(ds)
        np.testing.assert_array_equal(got, np.asarray(ds["surface_pressure"][0]))
    assert (got != 99999.0).all()
