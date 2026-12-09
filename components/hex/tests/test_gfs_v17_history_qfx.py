"""A gfs_v17 history frame writes the host's moisture flux as qfx and no zero GWDO placeholders (0.7.6 user walk).

THE BREAKAGE THIS PREVENTS (60 km global gfs_v17 from GFS, binary64 and binary32 pools alike): the GFS v17 host
publishes hfx and lh into the seam but no moisture flux, so every cuda-history frame wrote qfx = 0 in every cell
while lh averaged 83-99 W/m2; and with no MPAS GWDO under gfs_v17 the frame wrote dusfcg, dvsfcg, dtaux3d, dtauy3d,
rubldiff and rvbldiff as zeros named for a drag the suite does apply.  Every other suite keeps its frame as before.

THE SECOND BREAKAGE (0.7.6 final wheels, 120 km global gfs_v17 from GFS): every gfs_v17 row runs the column-suite
backend, whose diagnostic_snapshot is its own copy and never reached the frozen backend's rule, so the final wheels
still wrote qfx = 0 and the six zero drag fields.  Each test runs on both backends.
"""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_arwen_physics_v841 as arwen
from woof.hex import cuda_suite_physics_v841 as suite

BACKENDS = {"frozen": arwen.PersistentTwoPhaseCudaPhysicsBackendV841,
            "suite": suite.PersistentSuiteCudaPhysicsBackendV841}
NCOL, NLEV = 6, 3


def _numpy_cupy() -> ModuleType:
    shim = ModuleType("cupy")
    for name in ("zeros", "array", "ascontiguousarray", "asarray", "float32", "float64", "where", "maximum"):
        setattr(shim, name, getattr(np, name))
    return shim


def _backend(*, gfs_group: bool):
    lh = np.linspace(-20.0, 400.0, NCOL, dtype=np.float32)
    arrays = {f"fields/{name}": np.full((1, 1, NCOL), value, dtype=np.float32)
              for name, value in (("tsk", 290.0), ("hfx", 30.0), ("qfx", 0.0), ("t2", 288.0))}
    arrays["fields/lh"] = lh.reshape(1, 1, NCOL).copy()
    arrays["fields/smois"] = np.full((4, 1, NCOL), 0.2, dtype=np.float32)
    arrays["fields/tslb"] = np.full((4, 1, NCOL), 285.0, dtype=np.float32)
    precip = {key: np.zeros(NCOL, dtype=np.float32) for key in ("RAINC", "RAINNC", "SNOWNC")}
    seam = SimpleNamespace(gfs_physics_group=gfs_group, accumulated_precipitation=lambda: precip, step_index=3,
                           elapsed_seconds=3600.0, call_counts={})
    fake = SimpleNamespace(
        _phase="boundary", _poll_or_drain_health_ledger=lambda drain: None, _private_binding_guard=lambda: None,
        _constructor=SimpleNamespace(n_levels=NLEV, n_columns=NCOL, n_soil_levels=4, physics=None,
                                     selection={"pbl_scheme": "satmedmf"}),
        _profile={"microphysics": "thompson"}, _seam=seam, _last_gwdo_result=None,
        _surface_service_history=lambda surface, cp: None, _validate_surface_classification=lambda: {},
        _validate_noahmp_census=lambda require: None, noahmp_routing_census=lambda: {}, _gwdo_static=None,
        _gwdo_calls=0, _surface_updates=None)
    return fake, {"identity": {}, "arrays": arrays, "scalars": {}}, lh


@pytest.fixture(params=sorted(BACKENDS))
def patched(monkeypatch, request):
    monkeypatch.setitem(sys.modules, "cupy", _numpy_cupy())
    for module in (arwen, suite):
        monkeypatch.setattr(module, "require_resident_array", lambda *a, **kw: None)
        monkeypatch.setattr(module, "history_cumulus_rain_rate", lambda *a, **kw: {})
    monkeypatch.setattr(suite, "required_precipitation_keys", lambda **kw: frozenset(("RAINC", "RAINNC", "SNOWNC")))
    monkeypatch.backend = BACKENDS[request.param]
    return monkeypatch


def _snapshot(patched, *, gfs_group: bool):
    fake, exported, lh = _backend(gfs_group=gfs_group)
    for module in (arwen, suite):
        patched.setattr(module, "diagnostic_export",
                        lambda seam, names, selective, resident: (exported, sorted(exported["arrays"])))
    return patched.backend.diagnostic_snapshot(fake, resident=True), lh


def test_gfs_v17_frame_qfx_is_the_hosts_moisture_flux(patched):
    snap, lh = _snapshot(patched, gfs_group=True)
    qfx = np.asarray(snap.surface["qfx"])
    assert qfx.dtype == np.float32 and qfx.shape == (NCOL,)
    np.testing.assert_allclose(qfx, lh / 2.5e6, rtol=1e-6)
    assert np.all((qfx != 0.0) == (lh != 0.0))


def test_gfs_v17_frame_writes_no_zero_gwdo_placeholders(patched):
    snap, _lh = _snapshot(patched, gfs_group=True)
    for name in ("dusfcg", "dvsfcg", "dtaux3d", "dtauy3d", "rubldiff", "rvbldiff"):
        assert name not in snap.gwdo, name


def test_every_other_suite_keeps_its_frame(patched):
    snap, _lh = _snapshot(patched, gfs_group=False)
    assert np.all(np.asarray(snap.surface["qfx"]) == 0.0)
    assert set(snap.gwdo) == {"dusfcg", "dvsfcg", "dtaux3d", "dtauy3d", "rubldiff", "rvbldiff"}


def test_frame_writers_require_the_drag_fields_only_off_gfs_v17():
    """The x4 history capture (every forecast door's frame) asks for the six drag fields only where the rule keeps
    them; a gfs_v17 frame without them would otherwise stop the run."""
    assert arwen.gfs_v17_history_frame(SimpleNamespace(gfs_physics_group=True))
    assert not arwen.gfs_v17_history_frame(SimpleNamespace(gfs_physics_group=False))
    assert not arwen.gfs_v17_history_frame(None)
    import inspect
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as x4
    source = inspect.getsource(x4.capture_snapshot)
    assert "_gfs_v17_history_frame(getattr(backend, \"_seam\", None))" in source
