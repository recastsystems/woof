"""An analysis file has its 2 m temperature beside it, for the first map of a forecast started from it. No card needed."""
import numpy as np
import pytest

pytest.importorskip("cupy")
nc = pytest.importorskip("netCDF4")
from woof_rda.engines.two_metre_record import beside, write_two_metre_record  # noqa: E402

N, NZ = 6, 3
T2 = np.linspace(290.0, 303.0, N, dtype=np.float32)
THETA = (300.0 + np.arange(N)[:, None] + 5.0 * np.arange(NZ)).astype(np.float32)


def _file(path, t2=T2):
    with nc.Dataset(str(path), "w") as ds:
        for d, m in (("Time", 1), ("nCells", N), ("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1)):
            ds.createDimension(d, m)
        ds.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = 100.0 * np.arange(NZ + 1)
        for k, v in (("theta", THETA), ("rho", 1.1), ("qv", 0.01)):
            ds.createVariable(k, "f4", ("Time", "nCells", "nVertLevels"))[0] = v
        ds.createVariable("surface_pressure", "f4", ("Time", "nCells"))[0] = 1e5
        if t2 is not None:
            ds.createVariable("t2m", "f4", ("Time", "nCells"))[0] = t2


def test_the_record_holds_the_files_own_values(tmp_path):
    _file(tmp_path / "an_1715.nc")
    assert write_two_metre_record(tmp_path / "an_1715.nc")
    assert beside(tmp_path / "an_1715.nc").name == "an_1715.nc.two-metre.npz"          # the name hex looks for
    with np.load(tmp_path / "an_1715.nc.two-metre.npz") as r:
        np.testing.assert_array_equal(r["t2"], T2)
        np.testing.assert_array_equal(r["theta"], THETA[:, 0])
        assert r["moved"].shape == (N,) and not r["moved"].any()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["an_1715.nc", "an_1715.nc.two-metre.npz"]


@pytest.mark.parametrize("t2", [None, np.where(np.arange(N) == 2, np.nan, T2)])
def test_without_a_usable_value_no_old_record_stays(tmp_path, t2):
    _file(tmp_path / "an.nc", t2)
    beside(tmp_path / "an.nc").write_bytes(b"of an earlier analysis")
    assert not write_two_metre_record(tmp_path / "an.nc")
    assert not beside(tmp_path / "an.nc").exists()


@pytest.mark.parametrize("mode", ["incremental", "direct"])
def test_both_ways_of_writing_leave_it(tmp_path, monkeypatch, mode):
    from woof_rda.engines.fourdvar import analysis_writer as unit

    _file(tmp_path / "bg.nc")

    class Model:
        def write_incremental_analysis_to_nc(self, opt, bg, init, end, out, stamp, update_diagnostics):
            _file(out)
            return {}

    monkeypatch.setattr(unit, "write_trajectory_endpoint_to_init_nc", lambda m, e, t, out, s: _file(out) or {})
    unit.write_analysis(Model(), {}, {}, init_nc=tmp_path / "bg.nc", bg_end_nc=tmp_path / "bg.nc", out_nc=tmp_path / "an.nc",
                        stamp="s", write_mode=mode, use_mo_surface=False, update_surface_diags=False)
    with np.load(beside(tmp_path / "an.nc")) as r:
        np.testing.assert_array_equal(r["t2"], T2)
