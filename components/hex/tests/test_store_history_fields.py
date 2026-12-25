"""A run kept as a store writes the cloud fractions the globe's cloud layers read, on both physics routes; a run kept
as no store writes the accumulated snow and graupel beside MPAS-A's own list, and nothing more (woof.hex.store_history).

THE BREAKAGE THESE PIN (25 Nov 2026, the 18Z 6 h card run for the globe): its history held no cldfrac and no
cldfrac_bl (MPAS-A's default output lists neither), so the globe's low, middle and high cloud came out 0 or 100 %.
"""
import argparse
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ENV = "WOOF_HEX_STORE_HISTORY"


def _layout(suite="convection_permitting"):
    from woof.hex.mpasphys import resolve_namelist
    from woof.hex.mpasphys.framework_backend_v842 import registry_source
    from woof.hex.mpasphys.pool_v842 import RegistryLayout
    text = f'&physics\nconfig_physics_suite="{suite}"\n/'
    return RegistryLayout(registry_source(), resolve_namelist(text), text,
        dict(nCells=2, nEdges=3, nVertices=2, maxEdges=6, maxEdges2=12, vertexDegree=3, nVertLevels=55))


def _streams(layout, path):
    from woof.hex.mpasphys.forecast_v842 import read_streams, write_default_streams
    written = write_default_streams(layout, path)
    return written.read_bytes(), {s.name: s for s in read_streams(written, layout)}


def test_a_store_run_on_the_mpas_route_writes_both_cloud_fractions(tmp_path, monkeypatch):
    layout = _layout()
    monkeypatch.delenv(ENV, raising=False)
    plain_bytes, plain = _streams(layout, tmp_path / "plain" / "streams.atmosphere")
    monkeypatch.setenv(ENV, "0")
    off_bytes, _ = _streams(layout, tmp_path / "off" / "streams.atmosphere")
    monkeypatch.setenv(ENV, "1")
    _bytes, kept = _streams(layout, tmp_path / "kept" / "streams.atmosphere")
    # MPAS-A's default output carries neither; a run kept as a store writes both (MYNN allocates cldfrac_bl here).
    assert "cldfrac" not in plain["output"].fields and "cldfrac_bl" not in plain["output"].fields
    assert {"cldfrac", "cldfrac_bl"} <= set(kept["output"].fields)
    assert set(kept["output"].fields) - set(plain["output"].fields) <= {"cldfrac", "cldfrac_bl", "swdnb"}
    # Only the history stream changes, and the setting's absence says the same as "0".
    assert {k: v.fields for k, v in kept.items() if k != "output"} == \
        {k: v.fields for k, v in plain.items() if k != "output"}
    assert off_bytes == plain_bytes


@pytest.mark.parametrize("suite", ["convection_permitting", "mesoscale_reference"])
@pytest.mark.parametrize("kept", ["0", "1"])
def test_every_run_on_the_mpas_route_stores_what_its_snowfall_maps_read(tmp_path, monkeypatch, suite, kept):
    """THE BREAKAGE THIS GUARDS (woof hex 0.7.13): MPAS-A's default output lists the accumulated rain and neither the
    snow nor the graupel, so no snowfall map could be drawn from a winter run, then or afterwards."""
    monkeypatch.setenv(ENV, kept)
    _bytes, streams = _streams(_layout(suite), tmp_path / "streams.atmosphere")
    assert {"snownc", "graupelnc", "rainnc"} <= set(streams["output"].fields)


def test_a_store_run_without_mynn_writes_the_radiation_cloud_fraction_only(tmp_path, monkeypatch):
    layout = _layout("mesoscale_reference")     # YSU: no MYNN package, so no cldfrac_bl is allocated
    monkeypatch.setenv(ENV, "1")
    _bytes, kept = _streams(layout, tmp_path / "kept" / "streams.atmosphere")
    assert "cldfrac" in kept["output"].fields and "cldfrac_bl" not in kept["output"].fields


def test_the_forecast_door_says_whether_the_run_is_kept_as_a_store(monkeypatch):
    from woof.hex import forecast_door
    seen = []
    monkeypatch.setattr(forecast_door, "_run_forecast", lambda arguments: seen.append(__import__("os").environ[ENV]) or 0)
    monkeypatch.setenv(ENV, "1")    # an outer value does not leak into a --no-store run
    assert forecast_door._run_forecast_with_ocean(argparse.Namespace(store=False)) == 0
    assert forecast_door._run_forecast_with_ocean(argparse.Namespace(store=True)) == 0
    assert forecast_door._run_forecast_with_ocean(argparse.Namespace()) == 0     # --store is the default
    assert seen == ["0", "1", "1"]


def _suite_backend(monkeypatch, pbl):
    from woof.hex import cuda_suite_physics_v841 as suite
    backend = object.__new__(suite.PersistentSuiteCudaPhysicsBackendV841)
    backend._phase = "boundary"
    backend._constructor = SimpleNamespace(n_levels=2, n_columns=3, n_soil_levels=0, physics={},
                                           selection={"pbl_scheme": pbl})
    backend._profile = {"microphysics": "wsm6"}
    backend._private_binding_guard = lambda: None
    backend._validate_surface_classification = lambda: {}
    backend._validate_noahmp_census = lambda require: None
    values = {"fields/q2": np.ones((1, 1, 3), np.float32),
              "fields/cldfra_bl": np.full((2, 1, 3), 0.25, np.float32),
              "fields/qc_bl": np.full((2, 1, 3), 1e-5, np.float32),
              "fields/qi_bl": np.full((2, 1, 3), 2e-6, np.float32)}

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


@pytest.mark.parametrize("pbl, written", [("bl_mynn", ["cldfrac_bl"]), ("ysu", [])])
def test_a_store_run_on_the_arwen_route_writes_the_native_cloud_fraction(monkeypatch, pbl, written):
    from woof.hex.drivers.run_cuda_v841_full_physics_x4 import _flatten_backend_diagnostics, backend_diagnostic_mapping
    backend = _suite_backend(monkeypatch, pbl)
    monkeypatch.setenv(ENV, "0")
    before = backend_diagnostic_mapping(backend.history_diagnostic_snapshot())
    assert "cloud" not in before
    monkeypatch.setenv(ENV, "1")
    kept = backend_diagnostic_mapping(backend.history_diagnostic_snapshot())
    arrays, _metadata = _flatten_backend_diagnostics(kept, sys.modules["cupy"], lambda value, cp: np.asarray(value))
    # The MYNN cloud fraction under its MPAS name, on levels x cells as the history writer files a 3-D field;
    # not MYNN's subgrid water and ice, and nothing for a boundary layer with no native cloud.
    assert sorted(name for name in arrays if name in ("cldfrac_bl", "qc_bl", "qi_bl", "cldfra_bl")) == written
    if written:
        assert arrays["cldfrac_bl"].shape == (2, 3) and float(arrays["cldfrac_bl"][0, 0]) == 0.25
    # A run kept as no store: the very same groups as before.
    assert set(before) == {"surface", "soil", "precipitation", "gwdo", "metadata", "receipt"}


@pytest.mark.parametrize("suite", ["convection_permitting", "mesoscale_reference"])
def test_every_run_on_the_mpas_route_stores_what_a_grib2_file_reads_of_the_surface(tmp_path, monkeypatch, suite):
    """With no friction velocity in the frames a GRIB2 file had no gust and no boundary layer height either."""
    monkeypatch.setenv(ENV, "0")
    streams = _streams(_layout(suite), tmp_path / "streams.atmosphere")[1]
    members = list(streams["output"].fields)
    assert {"swdnb", "ust", "ivgtyp", "shdmin", "shdmax", "vegfra", "hpbl"} <= set(members)
    assert len(members) == len(set(members))
    assert len(members) == len(set(members))


def test_the_arwen_route_writes_the_land_fields_a_run_holds_and_no_launch_fill(monkeypatch):
    from woof.hex import cuda_arwen_physics_v841 as arwen
    land = {"snowc", "lai", "canwat", "grdflx", "sfcrunoff", "udrunoff"}
    assert {"ust", "znt", *land} <= set(arwen._OPTIONAL_ARWEN_EXPORT_FIELDS)
    plain, gfs = SimpleNamespace(), SimpleNamespace(gfs_physics_group=True)
    assert arwen.unheld_land_fields(plain, 4) == frozenset() and arwen.unheld_land_fields(plain, 0) == land
    engine = SimpleNamespace(_GFS_LAND_PUBLISH=(("snowc", "x", 1.0), ("lai", "y", 1.0)))
    monkeypatch.setitem(sys.modules, "woof.core.mpas_column_suite", engine)
    assert arwen.unheld_land_fields(gfs, 4) == {"canwat", "grdflx", "sfcrunoff", "udrunoff"}
    del engine._GFS_LAND_PUBLISH            # an engine that publishes none of them
    assert arwen.unheld_land_fields(gfs, 4) == land


def test_the_leaf_area_of_land_ice_is_zero_and_not_the_undefined_value():
    """A 120 km tempo_edmf globe held -1e36 in the leaf area of its 1,337 ice cells, with no fill value on the file."""
    from woof.hex import cuda_arwen_physics_v841 as arwen
    leaf = np.array([[2.5, -1.0e36, 0.0, 4.7]], np.float32)
    held = arwen.without_undefined("lai", leaf, np)
    np.testing.assert_array_equal(held, np.array([[2.5, 0.0, 0.0, 4.7]], np.float32))
    assert held.dtype == np.float32
    assert arwen.without_undefined("grdflx", leaf, np) is leaf    # one field: any other value that large is a fault to see
