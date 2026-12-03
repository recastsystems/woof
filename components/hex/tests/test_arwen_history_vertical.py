"""The ArWen-physics route's history for a globe: the run's vertical grid beside it, and cloud fraction on request.

THE BREAKAGES THESE PIN (the 20 km, 127-level tempo_edmf globe of 25 Nov 2026):

* its history, grid and static files carry no zgrid, the frames were kept without the init, and the store made no
  height-based product until an init was built by hand (woof.hex.run_vertical: the forecast door now writes
  ``<out>/meta/zgrid.nc`` once, and store, products and levels find it);
* ``--history-field`` was refused on this route, so cloud fraction could not be asked for (store_history
  ARWEN_HISTORY_FIELDS: cldfrac, the radiation's held CLDFRA, is written on request; the default frames are as before).
"""
import argparse
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

FRAME = "cuda-history.2026-11-25_12.00.00.nc"


def _init(path, *, levels=3, cells=4, zoffset=0.0, with_land=True):
    with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as d:
        d.createDimension("nCells", cells)
        d.createDimension("nVertLevelsP1", levels + 1)
        d.createDimension("nVertLevels", levels)
        d.createDimension("Time", None)
        z = d.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))
        z.units = "m"
        z[:] = (np.arange(cells)[:, None] * 100.0 + np.arange(levels + 1)[None, :] * 1000.0 + zoffset).astype("f4")
        t = d.createVariable("ter", "f4", ("nCells",))
        t[:] = np.arange(cells, dtype="f4") * 100.0 + zoffset
        if with_land:
            d.createVariable("landmask", "i4", ("nCells",))[:] = np.array([1, 0, 1, 0][:cells], "i4")
            d.createVariable("ivgtyp", "i4", ("nCells",))[:] = np.array([7, 17, 5, 17][:cells], "i4")
        d.createVariable("rdzw", "f4", ("nVertLevels",))[:] = np.full(levels, 1e-3, "f4")
        d.createVariable("zz", "f4", ("nCells", "nVertLevelsP1"))[:] = 1.0     # not a field the products read
        d.createVariable("theta", "f4", ("Time", "nCells", "nVertLevels"))[:] = 300.0


def _frame(path, *, cells=4, levels=3, zgrid=None, ter=None):
    with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", cells)
        d.createDimension("nVertLevels", levels)
        d.createVariable("theta", "f4", ("Time", "nCells", "nVertLevels"))[0] = 290.0
        if ter is not None:
            d.createVariable("ter", "f4", ("Time", "nCells"))[0] = np.asarray(ter, "f4")
        if zgrid is not None:
            d.createDimension("nVertLevelsP1", levels + 1)
            d.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = np.asarray(zgrid, "f4")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    with netCDF4.Dataset(path) as d:
        return {name: np.array(v[...]) for name, v in d.variables.items()}, {n: len(x) for n, x in d.dimensions.items()}


def test_the_door_writes_the_runs_vertical_grid_beside_an_arwen_history_and_leaves_the_frames_alone(tmp_path, capsys):
    from woof.hex import forecast_door
    from woof.hex.run_vertical import VERTICAL_FILE
    init, out = tmp_path / "init.nc", tmp_path / "out"
    _init(init)
    out.mkdir()
    # An ArWen-route frame: ter (the terrain the model ran on) but no zgrid.
    _frame(out / FRAME, ter=[5.0, 105.0, 205.0, 305.0])
    before = _sha(out / FRAME)
    written = forecast_door.write_run_vertical(argparse.Namespace(out=out, init=init, static=None))
    assert written == out / VERTICAL_FILE and "VERTICAL" in capsys.readouterr().out
    assert _sha(out / FRAME) == before
    fields, dims = _read(written)
    with netCDF4.Dataset(init) as d:
        assert np.array_equal(fields["zgrid"], np.array(d["zgrid"][:])) and fields["zgrid"].dtype == np.float32
        assert np.array_equal(fields["landmask"], np.array(d["landmask"][:])) and fields["ivgtyp"].dtype == np.int32
    # The frame's own terrain wins over the init's; only the fields the products read are copied.
    assert fields["ter"].tolist() == [5.0, 105.0, 205.0, 305.0]
    assert set(fields) == {"zgrid", "ter", "landmask", "ivgtyp", "rdzw"}
    assert dims["nCells"] == 4 and dims["nVertLevelsP1"] == 4


def test_the_frames_own_zgrid_and_the_runs_invariant_win_over_the_init(tmp_path):
    from woof.hex.run_vertical import write_vertical_file
    init, invariant = tmp_path / "init.nc", tmp_path / "invariant.nc"
    _init(init)
    _init(invariant, zoffset=0.5, with_land=False)
    out = tmp_path / "a"
    out.mkdir()
    _frame(out / FRAME)
    fields, _ = _read(write_vertical_file(out, init=init, grid_source=invariant, history=out / FRAME))
    assert float(fields["zgrid"][0, 0]) == 0.5        # the invariant the driver read its grid from
    assert int(fields["landmask"][0]) == 1             # land fields from the init
    mpas = tmp_path / "b"
    mpas.mkdir()
    own = np.full((4, 4), 42.0)
    _frame(mpas / FRAME, zgrid=own)                    # an MPAS-route frame carries zgrid itself
    fields, _ = _read(write_vertical_file(mpas, init=init, history=mpas / FRAME))
    assert np.array_equal(fields["zgrid"], own)


def test_no_history_no_file_and_a_failure_is_one_line_not_an_error(tmp_path, capsys):
    from woof.hex import forecast_door
    out = tmp_path / "out"
    out.mkdir()
    assert forecast_door.write_run_vertical(argparse.Namespace(out=out, init=tmp_path / "init.nc", static=None)) is None
    assert not (out / "meta").exists()
    _frame(out / FRAME)
    assert forecast_door.write_run_vertical(argparse.Namespace(out=out, init=tmp_path / "gone.nc", static=None)) is None
    assert "not written" in capsys.readouterr().out and not (out / "meta" / "zgrid.nc").exists()


def test_store_products_and_levels_take_the_runs_own_vertical_grid_when_the_init_is_gone(tmp_path):
    from woof.hex.run_vertical import VERTICAL_FILE, resolve_init
    run = tmp_path / "run"
    (run / "meta").mkdir(parents=True)
    own = run / VERTICAL_FILE
    own.write_bytes(b"x")
    init = tmp_path / "init.nc"
    init.write_bytes(b"x")
    assert resolve_init("named.nc", str(init), run) == (Path("named.nc"), "--init")
    # The receipt's init while it is there: the store and products are the very bytes they were.
    assert resolve_init(None, str(init), run)[0] == init
    init.unlink()
    path, why = resolve_init(None, str(init), run)
    assert path == own and "no longer there" in why
    # Frames kept in a folder of their own: the vertical grid beside them, or one up.
    frames = tmp_path / "kept" / "frames"
    frames.mkdir(parents=True)
    (tmp_path / "kept" / "meta").mkdir()
    (tmp_path / "kept" / VERTICAL_FILE).write_bytes(b"x")
    assert resolve_init(None, None, None, [frames / FRAME])[0] == tmp_path / "kept" / VERTICAL_FILE
    assert resolve_init(None, None, tmp_path / "empty") == (None, "none")
    assert VERTICAL_FILE.name.startswith("zgrid") and VERTICAL_FILE.parent.name == "meta"   # levels' RUN/meta/zgrid*.nc


def test_the_product_door_no_longer_refuses_a_run_whose_init_is_gone_when_its_vertical_grid_is_kept(tmp_path, monkeypatch):
    from woof.hex import products_door as pd
    from woof.hex.run_vertical import VERTICAL_FILE
    run = tmp_path / "run"
    (run / "meta").mkdir(parents=True)
    _frame(run / FRAME)
    mesh = tmp_path / "grid.nc"
    mesh.write_bytes(b"x")
    monkeypatch.setattr(pd, "forecast_receipt", lambda d: {"mesh": {"grid": str(mesh)},
                                                           "init": {"path": str(tmp_path / "deleted-init.nc")}})
    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    monkeypatch.setattr(pd, "simulation_start", stop)
    namespace = argparse.Namespace(forecast=str(run), forecast_dir=None, history=None, mesh=None, init=None,
                                   simulation_start=None)
    with pytest.raises(pd.ProductDoorError, match="names a missing file"):
        pd.run_products(namespace)
    (run / VERTICAL_FILE).write_bytes(b"x")
    with pytest.raises(Stop):
        pd.run_products(namespace)


def test_the_door_takes_cloud_fraction_on_the_arwen_route_and_refuses_other_names(monkeypatch):
    from woof.hex import analysis_door, forecast_door
    from woof.hex.mpasphys import forecast_v842
    from woof.hex.store_history import HISTORY_FIELDS_ENV

    class Reached(Exception):
        pass

    monkeypatch.setattr(analysis_door, "resolve_analysis", lambda *a, **k: None)
    monkeypatch.setattr(forecast_v842, "native_route", lambda arguments, default_mode=None: (None, None))
    monkeypatch.setattr(forecast_door, "require_forecast_inputs", lambda *a, **k: None)
    monkeypatch.setattr(forecast_door, "load_registry", lambda *a, **k: {})
    monkeypatch.setattr(forecast_door, "resolve_repo", lambda *a, **k: None)
    monkeypatch.setattr(forecast_door, "resolve_request", lambda arguments: (_ for _ in ()).throw(Reached()))
    monkeypatch.delenv("WOOF_HEX_HOSTS", raising=False)
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "")
    with pytest.raises(Reached):
        forecast_door._run_forecast(argparse.Namespace(history_field=["cldfrac", "cldfrac"]))
    assert __import__("os").environ[HISTORY_FIELDS_ENV] == "cldfrac"
    with pytest.raises(forecast_door.ForecastDoorRefusal, match="--history-field qv: the WOOF-ArWen-physics route writes"):
        forecast_door._run_forecast(argparse.Namespace(history_field=["cldfrac", "qv"]))
    # The door clears the names before each run, so an outer value never leaks into a run that asked for none.
    seen = []
    monkeypatch.setattr(forecast_door, "_run_forecast",
                        lambda arguments: seen.append(__import__("os").environ[HISTORY_FIELDS_ENV]) or 0)
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "cldfrac")
    assert forecast_door._run_forecast_with_ocean(argparse.Namespace()) == 0 and seen == [""]


def _suite_backend(monkeypatch, pbl, *, radiation_cloud=True):
    from woof.hex import cuda_suite_physics_v841 as suite
    backend = object.__new__(suite.PersistentSuiteCudaPhysicsBackendV841)
    backend._phase = "boundary"
    backend._constructor = SimpleNamespace(n_levels=2, n_columns=3, n_soil_levels=0, physics={},
                                           selection={"pbl_scheme": pbl})
    backend._profile = {"microphysics": "tempo"}
    backend._private_binding_guard = lambda: None
    backend._validate_surface_classification = lambda: {}
    backend._validate_noahmp_census = lambda require: None
    values = {"fields/q2": np.ones((1, 1, 3), np.float32),
              "fields/cldfra_bl": np.full((2, 1, 3), 0.25, np.float32),
              "fields/qc_bl": np.full((2, 1, 3), 1e-5, np.float32),
              "fields/qi_bl": np.full((2, 1, 3), 2e-6, np.float32)}
    if radiation_cloud:
        values["diag/cldfra"] = np.arange(6, dtype=np.float32).reshape(2, 1, 3) / 10.0

    class Seam:
        step_index = 0
        elapsed_seconds = 0.
        call_counts = {}
        _cp = SimpleNamespace(asnumpy=lambda v: np.array(v, copy=True))

        def _restart_manifest(self):
            return dict(values)

        def export_state(self):
            return {"identity": {}, "arrays": {k: self._cp.asnumpy(v) for k, v in self._restart_manifest().items()},
                    "scalars": {}}

        def accumulated_precipitation(self):
            return {"RAINC": np.zeros(3, dtype=np.float32)}

    backend._seam = Seam()
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=np.asarray, ascontiguousarray=np.ascontiguousarray,
                                                             array=np.array, zeros=np.zeros, float32=np.float32,
                                                             ndarray=np.ndarray))
    monkeypatch.setattr(suite, "_REQUIRED_ARWEN_EXPORT_FIELDS", ("q2",))
    monkeypatch.setattr(suite, "_OPTIONAL_ARWEN_EXPORT_FIELDS", ())
    monkeypatch.setattr(suite, "require_resident_array", lambda *a, **k: None)
    monkeypatch.setattr(suite, "required_precipitation_keys", lambda **k: {"RAINC"})
    return backend


def _written(backend):
    from woof.hex.drivers.run_cuda_v841_full_physics_x4 import _flatten_backend_diagnostics, backend_diagnostic_mapping
    mapped = backend_diagnostic_mapping(backend.history_diagnostic_snapshot())
    arrays, _ = _flatten_backend_diagnostics(mapped, sys.modules["cupy"], lambda value, cp: np.asarray(value))
    return mapped, arrays


@pytest.mark.parametrize("store", ["0", "1"])
def test_cldfrac_on_request_is_the_radiations_cloud_fraction_on_tempo_edmfs_boundary_layer(monkeypatch, store):
    from woof.hex.store_history import ENV, HISTORY_FIELDS_ENV
    backend = _suite_backend(monkeypatch, "bl_satmedmf")
    monkeypatch.setenv(ENV, store)
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "")
    mapped, arrays = _written(backend)
    # Not asked for: the frame's groups and names are as before (the default tempo_edmf history is unchanged).
    assert "cloud" not in mapped and "cldfrac" not in arrays
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "cldfrac")
    mapped, arrays = _written(backend)
    assert sorted(mapped["cloud"]) == ["cldfrac"]
    # Levels x cells, as the history writer files a 3-D field, and the engine's own words (no clip, no fill).
    assert arrays["cldfrac"].shape == (2, 3)
    assert np.array_equal(arrays["cldfrac"], np.arange(6, dtype=np.float32).reshape(2, 3) / 10.0)


def test_cldfrac_beside_mynns_and_refusals_by_name(monkeypatch):
    from woof.hex.store_history import ENV, HISTORY_FIELDS_ENV, require_requested
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "cldfrac")
    _mapped, arrays = _written(_suite_backend(monkeypatch, "bl_mynn"))
    assert {"cldfrac", "cldfrac_bl"} <= set(arrays) and float(arrays["cldfrac_bl"][0, 0]) == 0.25
    with pytest.raises(ValueError, match="radiation holds no cloud fraction"):
        _written(_suite_backend(monkeypatch, "bl_satmedmf", radiation_cloud=False))
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "cldfrac_bl")
    with pytest.raises(ValueError, match="holds no native subgrid cloud fraction"):
        _written(_suite_backend(monkeypatch, "bl_satmedmf"))
    # A frame that reaches the writer without a requested field stops the run, naming it.
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "cldfrac")
    with pytest.raises(ValueError, match="--history-field cldfrac: the hour 1 history snapshot carries none"):
        require_requested({"theta": 1}, "the hour 1 history snapshot")
    require_requested({"cldfrac": 1}, "a frame")


def test_the_frozen_engine_lane_refuses_a_requested_field_by_name(monkeypatch):
    from woof.hex import cuda_arwen_physics_v841 as frozen
    from woof.hex.store_history import HISTORY_FIELDS_ENV
    backend = object.__new__(frozen.PersistentTwoPhaseCudaPhysicsBackendV841)
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "cldfrac")
    with pytest.raises(ValueError, match="--history-field cldfrac: this physics row runs the frozen engine lane"):
        backend.history_diagnostic_snapshot()


def test_the_door_takes_all_four_globe_fields_on_the_arwen_route(monkeypatch):
    from woof.hex import analysis_door, forecast_door
    from woof.hex.mpasphys import forecast_v842
    from woof.hex.store_history import HISTORY_FIELDS_ENV, arwen_field_names

    class Reached(Exception):
        pass

    monkeypatch.setattr(analysis_door, "resolve_analysis", lambda *a, **k: None)
    monkeypatch.setattr(forecast_v842, "native_route", lambda arguments, default_mode=None: (None, None))
    monkeypatch.setattr(forecast_door, "require_forecast_inputs", lambda *a, **k: None)
    monkeypatch.setattr(forecast_door, "resolve_request", lambda arguments: (_ for _ in ()).throw(Reached()))
    monkeypatch.delenv("WOOF_HEX_HOSTS", raising=False)
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "")
    four = ["cldfrac", "cldfrac_bl", "swdnb", "snownc"]
    assert set(arwen_field_names()) == set(four)
    with pytest.raises(Reached):
        forecast_door._run_forecast(argparse.Namespace(history_field=four))
    assert __import__("os").environ[HISTORY_FIELDS_ENV] == ",".join(four)
    with pytest.raises(forecast_door.ForecastDoorRefusal, match="--history-field rainc, qv: the WOOF-ArWen-physics route "
                                                               "writes only cldfrac, cldfrac_bl, swdnb, snownc"):
        forecast_door._run_forecast(argparse.Namespace(history_field=["swdnb", "rainc", "qv"]))


def test_swdnb_is_the_frames_swdown_and_snownc_must_be_in_the_frame(monkeypatch):
    from woof.hex.store_history import HISTORY_FIELDS_ENV, require_requested
    swdown = np.arange(4, dtype=np.float32)
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "swdnb,snownc")
    frame = {"swdown": swdown, "snownc": np.zeros(4, np.float32)}
    require_requested(frame, "the hour 1 history frame")
    assert frame["swdnb"] is swdown          # the same words, under MPAS's name
    with pytest.raises(ValueError, match="--history-field swdnb: the hour 1 history frame carries none"):
        require_requested({"snownc": 1}, "the hour 1 history frame")
    with pytest.raises(ValueError, match="--history-field snownc: the f000 history frame carries none"):
        require_requested({"swdown": swdown}, "the f000 history frame")
    # Not asked for: nothing is added to the frame.
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "")
    plain = {"swdown": swdown}
    require_requested(plain, "a frame")
    assert list(plain) == ["swdown"]


def test_the_frozen_engine_lane_takes_swdnb_and_snownc(monkeypatch):
    from woof.hex import cuda_arwen_physics_v841 as frozen
    from woof.hex.store_history import HISTORY_FIELDS_ENV
    backend = object.__new__(frozen.PersistentTwoPhaseCudaPhysicsBackendV841)
    backend.diagnostic_snapshot = lambda **k: "snapshot"
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "swdnb,snownc")
    assert backend.history_diagnostic_snapshot() == "snapshot"
    monkeypatch.setenv(HISTORY_FIELDS_ENV, "swdnb,cldfrac")
    with pytest.raises(ValueError, match="--history-field cldfrac: this physics row runs the frozen engine lane"):
        backend.history_diagnostic_snapshot()


@pytest.mark.parametrize("requested", ["swdnb", "snownc", "swdnb,snownc"])
def test_swdnb_and_snownc_alone_leave_the_suite_snapshot_as_before(monkeypatch, requested):
    from woof.hex.store_history import ENV, HISTORY_FIELDS_ENV
    backend = _suite_backend(monkeypatch, "bl_satmedmf")
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv(HISTORY_FIELDS_ENV, requested)
    mapped, _arrays = _written(backend)
    assert "cloud" not in mapped


def test_cldfrac_bl_on_a_suite_without_mynn_is_refused_at_the_door():
    """tempo_edmf's boundary layer is SA-TKE-EDMF, so --history-field cldfrac_bl is refused before the run starts, not at
    its first frame (fails before: the door passed it and the first frame stopped the run). A MYNN suite, no suite,
    or a PBL override is left to the frame's own check."""
    from woof.hex.store_history import arwen_suite_refusal

    refusal = arwen_suite_refusal(["cldfrac_bl"], "tempo_edmf", None)
    assert refusal and "bl_satmedmf" in refusal and "cldfrac" in refusal
    assert arwen_suite_refusal(["cldfrac", "swdnb"], "tempo_edmf", None) is None
    assert arwen_suite_refusal(["cldfrac_bl"], "rrfs_v2_dev", None) is None
    assert arwen_suite_refusal(["cldfrac_bl"], None, None) is None
    assert arwen_suite_refusal(["cldfrac_bl"], "tempo_edmf", ["config_pbl_scheme=bl_mynnedmf"]) is None
    import inspect
    from woof.hex import forecast_door
    assert "arwen_suite_refusal(" in inspect.getsource(forecast_door)
