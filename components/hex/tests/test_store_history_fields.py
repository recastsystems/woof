"""A run kept as a store writes the cloud fractions the globe's cloud layers read, on both physics routes; a run kept
as no store writes its history as before (woof.hex.store_history rows).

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
    assert set(kept["output"].fields) - set(plain["output"].fields) <= {"cldfrac", "cldfrac_bl", "swdnb", "snownc"}
    # Only the history stream changes; a run kept as no store writes the very same streams file as before.
    assert {k: v.fields for k, v in kept.items() if k != "output"} == \
        {k: v.fields for k, v in plain.items() if k != "output"}
    assert off_bytes == plain_bytes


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
